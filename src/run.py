import hashlib
import random
import re
from pathlib import Path

from src.docs_crew import run_docs
from src.scoring_crew import run_scoring, _score_with_structs
from src.models import CandidateProfile, JobPosting

THRESHOLD = 70  # configurable si se necesita más adelante
FORCE_GENERATE = True  # poner True para forzar generación de docs aunque no pase umbral
USE_PARSE_CACHE = True


def _slugify(text: str, fallback: str) -> str:
    if not text:
        return fallback
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return slug or fallback


def _hash_text(*parts: str) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p.encode("utf-8"))
    return h.hexdigest()


def main():
    profile_md = Path("inputs/profile.md").read_text(encoding="utf-8")
    cv_base_md = Path("inputs/cv_base.md").read_text(encoding="utf-8")
    job_posting_md = Path("inputs/job_posting.md").read_text(encoding="utf-8")

    cache_dir = Path("outputs/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    candidate_hash = _hash_text(profile_md, cv_base_md)
    job_hash = _hash_text(job_posting_md)

    cand_cache_path = cache_dir / f"candidate_{candidate_hash}.json"
    job_cache_path = cache_dir / f"job_{job_hash}.json"

    candidate = None
    job = None
    fit = None

    use_cached_parses = USE_PARSE_CACHE and cand_cache_path.exists() and job_cache_path.exists()

    if use_cached_parses:
        print("Usando parseos cacheados (candidate/job).")
        candidate = CandidateProfile.model_validate_json(cand_cache_path.read_text(encoding="utf-8"))
        job = JobPosting.model_validate_json(job_cache_path.read_text(encoding="utf-8"))
        fit = _score_with_structs(
            job=job,
            candidate=candidate,
            job_posting_md=job_posting_md,
            profile_md=profile_md,
            cv_base_md=cv_base_md,
            llm="gpt-4o-mini",
            verbose=True,
        )
    else:
        fit, job, candidate = run_scoring(profile_md, cv_base_md, job_posting_md, llm="gpt-4o-mini")
        # Persist parsed structures for reuse.
        cand_cache_path.write_text(candidate.model_dump_json(indent=2), encoding="utf-8")
        job_cache_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")

    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/fit_result.json").write_text(fit.model_dump_json(indent=2), encoding="utf-8")

    print(f"Score: {fit.score} | Bucket: {fit.bucket}")
    print("Top reasons:")
    for r in fit.reasons[:5]:
        print("-", r)

    print("\nParsed CandidateProfile (graduation + idiomas + tags):")
    print("  is_graduate:", candidate.is_graduate)
    print("  degree_name:", candidate.degree_name)
    print("  degree_tags:", candidate.degree_tags)
    print("  english_level:", candidate.english_level)
    print("  languages_raw:", candidate.languages_raw)

    print("\nParsed JobPosting (educación + inglés):")
    print("  education_requires_student:", job.education_requires_student)
    print("  education_requires_graduate:", job.education_requires_graduate)
    print("  education_degree_names:", job.education_degree_names)
    print("  education_degree_tags_accepted:", job.education_degree_tags_accepted)
    print("  english_required_min:", job.english_required_min)

    print("\nChecks (first 10):")
    for chk in fit.checks[:10]:
        print(f"  - {chk.kind.upper()} | {chk.requirement} | matched={chk.matched} | evidence={chk.evidence} | gap={chk.gap}")

    should_generate = fit.score >= THRESHOLD or FORCE_GENERATE
    if not should_generate:
        print("\nNo pasa umbral y force_generate=False: no generamos docs.")
        return

    print("\nGenerando documentos (docs_crew)...")
    docs = run_docs(
        profile_md=profile_md,
        cv_base_md=cv_base_md,
        job_posting_md=job_posting_md,
        job_struct=job,
        cand_struct=candidate,
        fit=fit,
        llm="gpt-4o-mini",
    )

    company_slug = _slugify(job.company or "unknown-company", "unknown-company")
    title_slug = _slugify(job.title or "", f"role-{random.randint(1000, 9999)}")
    out_dir = Path("outputs") / company_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    cv_path = out_dir / f"cv_tailored_{title_slug}.md"
    cl_path = out_dir / f"cover_letter_{title_slug}.md"
    kit_path = out_dir / f"apply_kit_{title_slug}.md"
    meta_path = out_dir / f"docs_meta_{title_slug}.json"

    cv_path.write_text(docs.cv_md, encoding="utf-8")
    cl_path.write_text(docs.cover_letter_md, encoding="utf-8")
    apply_kit_with_score = f"Fit score: {fit.score}/100\n\n{docs.apply_kit_md}"
    kit_path.write_text(apply_kit_with_score, encoding="utf-8")
    meta_path.write_text(docs.model_dump_json(indent=2), encoding="utf-8")

    print(f"Docs generados en idioma {docs.language} (confianza {docs.language_confidence}).")
    print("Resumen de cambios:")
    for change in docs.changes_summary[:10]:
        print(" -", change)
    if docs.claims_risk:
        print("Riesgos/claims a revisar:")
        for risk in docs.claims_risk:
            print(" -", risk)
    else:
        print("Sin riesgos detectados por QA.")


if __name__ == "__main__":
    main()
