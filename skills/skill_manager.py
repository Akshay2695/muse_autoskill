"""
SkillManager: high-level skill lifecycle management.

The paper (§3.6) defines two management operations:

  Merge
    When two skills are near-duplicates (cosine similarity of their description
    embeddings ≥ MERGE_SIMILARITY_THRESHOLD), the LLM is asked to produce a
    unified skill.  The merged result replaces both originals.
    Built-in skills are never merged or removed.

  Prune
    Skills that have failed PRUNE_FAILURE_THRESHOLD times and have never been
    successfully used are removed from the bank.  Built-in skills are exempt.
    This delegates directly to SkillBank.prune_stale().

Embedding strategy
    The paper uses embedding cosine-similarity.  We use a lightweight
    bag-of-words TF-IDF cosine approximation by default to avoid a mandatory
    OpenAI embeddings API call, but the class accepts a custom embed_fn
    for when the caller wants real embeddings.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional

import openai

from config import (
    MAX_TOKENS,
    MERGE_SIMILARITY_THRESHOLD,
    MODEL_TIMEOUT_SECONDS,
    OPENAI_MODEL,
    build_openai_client,
    resolve_model,
)
from skills.embedding import cosine as _embedding_cosine
from skills.skill_bank import SkillBank
from skills.skill_schema import parse_skill_md

logger = logging.getLogger(__name__)

EmbedFn = Callable[[str], list[float]]

_MERGE_PROMPT = """\
Two skills in our agent's skill bank are near-duplicates. Merge them into a
single, improved skill that covers both use-cases without redundancy.

Skill A name        : {name_a}
Skill A description : {desc_a}
Skill A body:
{body_a}

Skill B name        : {name_b}
Skill B description : {desc_b}
Skill B body:
{body_b}

Write a complete SKILL.md for the merged skill.  Choose the better of the two
names (or create a new, more descriptive one).  Keep the best parts of both.

The SKILL.md must begin with a YAML frontmatter block (---) followed by
Markdown sections: When to use, Core principles, Recommended tools and
libraries, Workflow.

Output ONLY the raw SKILL.md content.  No commentary, no fences.
"""


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class MergeResult:
    """Outcome of a single merge operation."""
    merged: bool
    name_a: str
    name_b: str
    merged_name: Optional[str] = None
    error: Optional[str] = None

    def __str__(self) -> str:
        if self.merged:
            return f"MergeResult[OK] {self.name_a} + {self.name_b} → {self.merged_name}"
        return f"MergeResult[FAIL] {self.name_a} + {self.name_b}: {self.error}"


# ---------------------------------------------------------------------------
# SkillManager
# ---------------------------------------------------------------------------

class SkillManager:
    """
    High-level lifecycle management for the SkillBank.

    Parameters
    ----------
    skill_bank : live SkillBank instance
    model      : OpenAI model for merge generation
    embed_fn   : optional embedding function; falls back to TF-IDF cosine
    """

    def __init__(
        self,
        skill_bank: SkillBank,
        *,
        model: Optional[str] = None,
        embed_fn: Optional[EmbedFn] = None,
        client: Optional[openai.OpenAI] = None,
    ):
        self.skill_bank = skill_bank
        self.model = resolve_model(model or OPENAI_MODEL)
        self._embed_fn = embed_fn
        self._client: Optional[openai.OpenAI] = client

    # ------------------------------------------------------------------
    # Prune
    # ------------------------------------------------------------------

    def prune(self) -> list[str]:
        """
        Remove all skills that exceed the failure threshold and have 0 uses.

        Built-in skills are never pruned.
        Returns the list of pruned skill names.
        """
        pruned = self.skill_bank.prune_stale()
        if pruned:
            logger.info("Pruned %d skill(s): %s", len(pruned), pruned)
        return pruned

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def find_merge_candidates(self) -> list[tuple[str, str, float]]:
        """
        Return pairs of skills with similarity ≥ MERGE_SIMILARITY_THRESHOLD.

        Returns a list of (name_a, name_b, similarity) triples, sorted by
        similarity descending.  Built-in skills are excluded.
        """
        names = [
            n for n in self.skill_bank.names()
            if not (self.skill_bank.get_meta(n) and self.skill_bank.get_meta(n).is_builtin)
        ]
        candidates: list[tuple[str, str, float]] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                pkg_a = self.skill_bank.get(a)
                pkg_b = self.skill_bank.get(b)
                if pkg_a is None or pkg_b is None:
                    continue
                sim = self._similarity(pkg_a.description, pkg_b.description)
                if sim >= MERGE_SIMILARITY_THRESHOLD:
                    candidates.append((a, b, sim))
        candidates.sort(key=lambda t: t[2], reverse=True)
        return candidates

    def merge(self, name_a: str, name_b: str) -> MergeResult:
        """
        Merge two skills into one via the LLM and update the bank.

        The merged skill replaces both originals.  If either is a built-in,
        the merge is refused.
        """
        meta_a = self.skill_bank.get_meta(name_a)
        meta_b = self.skill_bank.get_meta(name_b)
        if (meta_a and meta_a.is_builtin) or (meta_b and meta_b.is_builtin):
            return MergeResult(
                merged=False, name_a=name_a, name_b=name_b,
                error="Cannot merge built-in skills.",
            )

        pkg_a = self.skill_bank.get(name_a)
        pkg_b = self.skill_bank.get(name_b)
        if pkg_a is None or pkg_b is None:
            return MergeResult(
                merged=False, name_a=name_a, name_b=name_b,
                error="One or both skills not found.",
            )

        prompt = _MERGE_PROMPT.format(
            name_a=name_a, desc_a=pkg_a.description, body_a=pkg_a.body[:1500],
            name_b=name_b, desc_b=pkg_b.description, body_b=pkg_b.body[:1500],
        )
        try:
            skill_md_text = self._llm_generate(prompt)
        except Exception as exc:
            return MergeResult(
                merged=False, name_a=name_a, name_b=name_b,
                error=f"LLM error: {exc}",
            )

        try:
            fm, body = parse_skill_md(skill_md_text)
        except Exception as exc:
            return MergeResult(
                merged=False, name_a=name_a, name_b=name_b,
                error=f"LLM returned invalid SKILL.md: {exc}",
            )

        merged_name = fm.name

        # Register the merged skill (overwrite if it clashes with one of the inputs)
        import tempfile
        from pathlib import Path
        from skills.skill_schema import scaffold_skill_package

        with tempfile.TemporaryDirectory(prefix="autoskill_merge_") as tmpdir:
            merged_dir = Path(tmpdir) / merged_name
            scaffold_skill_package(merged_dir, fm, body)
            # Inherit usage stats from the more-used original
            overwrite_existing = merged_name in (name_a, name_b)
            self.skill_bank.register_from_dir(
                merged_dir,
                overwrite=overwrite_existing or merged_name in self.skill_bank,
            )

        # Remove the originals (unless the merged name kept one of them)
        for orig in (name_a, name_b):
            if orig != merged_name and orig in self.skill_bank:
                self.skill_bank.remove(orig)

        logger.info("Merged '%s' + '%s' → '%s'", name_a, name_b, merged_name)
        return MergeResult(merged=True, name_a=name_a, name_b=name_b, merged_name=merged_name)

    def merge_all_candidates(self) -> list[MergeResult]:
        """Find and merge all candidate pairs above the similarity threshold."""
        results = []
        already_merged: set[str] = set()
        for name_a, name_b, sim in self.find_merge_candidates():
            if name_a in already_merged or name_b in already_merged:
                continue
            logger.info("Merging '%s' + '%s' (sim=%.3f)", name_a, name_b, sim)
            result = self.merge(name_a, name_b)
            results.append(result)
            if result.merged:
                already_merged.add(name_a)
                already_merged.add(name_b)
        return results

    # ------------------------------------------------------------------
    # Similarity
    # ------------------------------------------------------------------

    def _similarity(self, text_a: str, text_b: str) -> float:
        """Return cosine similarity between two texts.

        Uses real embeddings when ``embed_fn`` is wired; falls back to
        bag-of-words TF-IDF cosine when it is not.
        """
        if self._embed_fn is not None:
            vec_a = self._embed_fn(text_a)
            vec_b = self._embed_fn(text_b)
            return _embedding_cosine(vec_a, vec_b)
        return _tfidf_cosine(text_a, text_b)

    # ------------------------------------------------------------------
    # LLM
    # ------------------------------------------------------------------

    def _llm_generate(self, prompt: str) -> str:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content.strip()

    def _get_client(self) -> openai.OpenAI:
        if self._client is None:
            self._client = build_openai_client(timeout=MODEL_TIMEOUT_SECONDS)
        return self._client

    def set_client(self, client: openai.OpenAI) -> None:
        """Replace the LLM client (e.g. to share the agent's client)."""
        self._client = client


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _tfidf_cosine(a: str, b: str) -> float:
    """
    Lightweight bag-of-words cosine similarity (no IDF weighting).

    Good enough to detect near-identical descriptions; replace with real
    embeddings for production use.
    """
    tokens_a = Counter(_tokenise(a))
    tokens_b = Counter(_tokenise(b))
    vocab = set(tokens_a) | set(tokens_b)
    if not vocab:
        return 0.0

    dot = sum(tokens_a.get(t, 0) * tokens_b.get(t, 0) for t in vocab)
    norm_a = math.sqrt(sum(v * v for v in tokens_a.values()))
    norm_b = math.sqrt(sum(v * v for v in tokens_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


