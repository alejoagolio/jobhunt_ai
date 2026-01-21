from typing import Tuple

from crewai import Agent, Task, Crew, Process

from .models import JobPosting, CandidateProfile, FitResult


def build_scoring_crew(llm: str = "gpt-4o-mini", verbose: bool = True):
    job_parser = Agent(
        role="Job Posting Parser",
        goal="Convertir una oferta de trabajo en un JSON estructurado y limpio.",
        backstory=(
            "Sos excelente extrayendo requisitos, responsabilidades, seniority y tech stack "
            "a partir de texto desordenado. No inventes: si no está, lo dejás como null/lista vacía."
        ),
        llm=llm,
        verbose=verbose,
    )

    candidate_parser = Agent(
        role="Candidate Profile Parser",
        goal="Convertir profile.md + cv_base.md en un CandidateProfile estructurado.",
        backstory=(
            "Sos meticuloso: solo extraés lo que está explícitamente en los inputs. "
            "No agregás experiencia, años, ni skills que no aparezcan."
        ),
        llm=llm,
        verbose=verbose,
    )

    fit_scorer = Agent(
        role="Fit Scorer",
        goal="Calcular un score 0-100 y explicar el match candidato × puesto con evidencia.",
        backstory=(
            "Sos un recruiter técnico. Priorizás MUST-HAVES. Penalizás fuerte si faltan requisitos excluyentes. "
            "Cada 'matched' debe tener evidencia: una cita literal de un bullet/skill del CandidateProfile."
        ),
        llm=llm,
        verbose=verbose,
    )

    qa_checker = Agent(
        role="Fit QA / Consistency Checker",
        goal="Revisar y corregir el FitResult para que sea consistente, con evidencia y sin contradicciones.",
        backstory=(
            "Actúas como control de calidad: verificás que inglés y educación se hayan evaluado bien, "
            "que los checks tengan evidencia y que reasons/gaps estén alineados con los checks."
        ),
        llm=llm,
        verbose=verbose,
    )

    parse_job = Task(
        description=(
            "Parseá el siguiente job posting (texto completo) y construí JobPosting.\n"
            "Reglas de educación y afines:\n"
            "- Marcá education_requires_student=true si pide estudiante regular/avanzado.\n"
            "- Marcá education_requires_graduate=true si pide graduado/egresado.\n"
            "- education_degree_names: lista literal de carreras mencionadas (split por coma u 'o').\n"
            "- Si aparece 'o afines', generar education_degree_tags_accepted con tags amplios apropiados:\n"
            "  * Si menciona Cs Económicas/Administración/Marketing/Economía/Negocios -> incluir business y economics.\n"
            "  * Si menciona Ciencias de Datos/Negocios Digitales -> incluir data y tech y business.\n"
            "  * Si menciona Ingenierías -> incluir engineering.\n"
            "  * Si es ambiguo, incluir los tags más cercanos; no lo dejes vacío si hay 'afines'.\n"
            "- english_required_min: mapeo estricto -> 'intermedio/avanzado' = intermediate; 'avanzado' = advanced; 'básico' = basic; si no menciona = none.\n"
            "- Mantener responsibilities, requirements_must, requirements_nice, tech_stack, keywords, apply_link.\n\n"
            "JOB_POSTING:\n{job_posting_md}"
        ),
        expected_output="Un JobPosting completo y consistente.",
        agent=job_parser,
        output_pydantic=JobPosting,
    )

    parse_candidate = Task(
        description=(
            "Parseá el perfil del candidato (profile.md + cv_base.md) y construí CandidateProfile.\n"
            "Campos obligatorios y normalizados:\n"
            "- english_level: escala fija none/basic/intermediate/advanced/native. Mapear: 'básico'->basic; 'intermedio'->intermediate; 'avanzado' o 'bilingüe'->advanced; 'nativo'->native; sin mención->none.\n"
            "- is_graduate: true si hay evidencia de graduación/fecha (graduado, graduación dic 2025, egresado, etc.).\n"
            "- degree_name: nombre exacto del título si aparece.\n"
            "- degree_tags: tags canónicos basados en el título/perfil. Regla: 'Licenciatura en Tecnología Digital' debe incluir 'tech'. Agregar 'business' o 'data' solo si está explícito en el perfil (combinación tecnología+negocio o skills de data/ML). No inventar tags.\n"
            "- languages_raw: lista con el texto literal del bloque de idiomas.\n"
            "- No inventes nada: si no está, null o lista vacía.\n\n"
            "PROFILE_MD:\n{profile_md}\n\nCV_BASE_MD:\n{cv_base_md}"
        ),
        expected_output="Un CandidateProfile completo y consistente.",
        agent=candidate_parser,
        output_pydantic=CandidateProfile,
    )

    score_fit = Task(
        description=(
            "Usando JobPosting y CandidateProfile (context), calculá FitResult:\n"
            "- score 0-100 (prioridad: requirements_must)\n"
            "- bucket APPLY/MAYBE/NO\n"
            "- reasons (3-6) y gaps (0-6)\n"
            "- keywords para adaptar CV\n"
            "- checks: RequirementCheck para cada MUST y NICE\n"
            "Reglas duras:\n"
            "1) Nunca afirmar 'no se menciona X' si CandidateProfile tiene valor para X (ej: english_level != none).\n"
            "2) Inglés: si job.english_required_min=intermediate y candidate.english_level en {intermediate,advanced,native} => matched. "
            "Si job=advanced y candidate en {advanced,native} => matched.\n"
            "3) Educación: si job requiere student y candidate.is_graduate=true => normalmente NO cumple (a menos que el aviso diga estudiante o graduado). "
            "Si job requiere graduate y candidate.is_graduate=true => cumple. "
            "Si job tiene education_degree_tags_accepted y intersecta con candidate.degree_tags => cumple por afinidad. "
            "Si no hay 'afines' y enumera carreras, ser más estricto.\n"
            "4) Todas las reasons y gaps deben derivarse de checks. Cada check matched=true requiere evidence literal del CandidateProfile (idiomas/educación/skills/bullets). No inventar evidence.\n"
            "5) MUST no cumplidos penalizan fuerte. Inglés/educación son hard gates: si fallan, bucket normalmente NO; "
            "si hay ambigüedad por 'afines', bajar confidence y dejar MAYBE si corresponde.\n"
            "6) Setear confidence=low si hubo ambigüedad o faltó info."
        ),
        expected_output="Un FitResult validado (Pydantic) con evidencia y checks.",
        agent=fit_scorer,
        context=[parse_job, parse_candidate],
        output_pydantic=FitResult,
    )

    qa_fit = Task(
        description=(
            "Control de calidad sobre FitResult. Revisá JobPosting + CandidateProfile + FitResult y devolvé un FitResult corregido.\n"
            "Chequeos obligatorios:\n"
            "1) Si FitResult dice que inglés falta pero candidate.english_level != none => corregir check/reasons/gaps.\n"
            "2) Si JobPosting tiene education_degree_tags_accepted no vacío y hay intersección con candidate.degree_tags pero FitResult marcó false => corregir a matched=true con evidencia.\n"
            "3) Reasons/gaps deben estar respaldados por checks y no contradecirlos. Si hay contradicción, corrige reasons/gaps.\n"
            "4) Si matched=true sin evidence, degradar a matched=false o proveer evidencia literal; si no hay evidencia explícita, preferir matched=false.\n"
            "5) Si hay dudas, bajá score y confidence (nunca inventes faltantes).\n"
            "Mantené las reglas de evidencia: siempre cita literal del CandidateProfile."
        ),
        expected_output="Un FitResult consistente y corregido.",
        agent=qa_checker,
        context=[parse_job, parse_candidate, score_fit],
        output_pydantic=FitResult,
    )

    crew = Crew(
        agents=[job_parser, candidate_parser, fit_scorer, qa_checker],
        tasks=[parse_job, parse_candidate, score_fit, qa_fit],
        process=Process.sequential,
        verbose=verbose,
    )

    return crew, parse_job, parse_candidate, score_fit, qa_fit


def _score_with_structs(
    job: JobPosting,
    candidate: CandidateProfile,
    job_posting_md: str,
    profile_md: str,
    cv_base_md: str,
    llm: str,
    verbose: bool = True,
) -> FitResult:
    scorer = Agent(
        role="Fit Scorer (cached parse)",
        goal="Calcular un score 0-100 y explicar el match candidato × puesto con evidencia.",
        backstory=(
            "Usas los JSON parseados ya provistos (JobPosting y CandidateProfile). "
            "Priorizás MUST-HAVES, educación e inglés con reglas claras. Cada matched necesita evidencia literal."
        ),
        llm=llm,
        verbose=verbose,
    )

    qa_checker = Agent(
        role="Fit QA / Consistency Checker",
        goal="Revisar y corregir el FitResult para que sea consistente, con evidencia y sin contradicciones.",
        backstory="Control de calidad conservador. Prefiere bajar score/confidence antes que inventar.",
        llm=llm,
        verbose=verbose,
    )

    score_task = Task(
        description=(
            "Usando los JSON parseados, calcula FitResult:\n"
            f"JOB_STRUCT:\n{job.model_dump_json(indent=2)}\n\n"
            f"CANDIDATE_STRUCT:\n{candidate.model_dump_json(indent=2)}\n\n"
            "Inputs de texto (referencia):\n"
            f"JOB_POSTING_MD:\n{job_posting_md}\n\nPROFILE_MD:\n{profile_md}\n\nCV_BASE_MD:\n{cv_base_md}\n\n"
            "Reglas duras:\n"
            "1) Nunca afirmar 'no se menciona X' si CandidateProfile tiene valor para X (ej: english_level != none).\n"
            "2) Inglés: si job.english_required_min=intermediate y candidate.english_level en {intermediate,advanced,native} => matched. "
            "Si job=advanced y candidate en {advanced,native} => matched.\n"
            "3) Educación: si job requiere student y candidate.is_graduate=true => normalmente NO cumple (a menos que el aviso diga estudiante o graduado). "
            "Si job requiere graduate y candidate.is_graduate=true => cumple. "
            "Si job tiene education_degree_tags_accepted y intersecta con candidate.degree_tags => cumple por afinidad. "
            "Si no hay 'afines' y enumera carreras, ser más estricto.\n"
            "4) Todas las reasons y gaps deben derivarse de checks. Cada check matched=true requiere evidence literal del CandidateProfile (idiomas/educación/skills/bullets). No inventar evidence.\n"
            "5) MUST no cumplidos penalizan fuerte. Inglés/educación son hard gates: si fallan, bucket normalmente NO; "
            "si hay ambigüedad por 'afines', bajar confidence y dejar MAYBE si corresponde.\n"
            "6) Setear confidence=low si hubo ambigüedad o faltó info."
        ),
        expected_output="FitResult con checks y evidencia.",
        agent=scorer,
        output_pydantic=FitResult,
    )

    qa_task = Task(
        description=(
            "Control de calidad sobre FitResult. Revisá JobPosting + CandidateProfile + FitResult y devolvé un FitResult corregido.\n"
            "Chequeos obligatorios:\n"
            "1) Si FitResult dice que inglés falta pero candidate.english_level != none => corregir check/reasons/gaps.\n"
            "2) Si JobPosting tiene education_degree_tags_accepted no vacío y hay intersección con candidate.degree_tags pero FitResult marcó false => corregir a matched=true con evidencia.\n"
            "3) Reasons/gaps deben estar respaldados por checks y no contradecirlos. Si hay contradicción, corrige reasons/gaps.\n"
            "4) Si matched=true sin evidence, degradar a matched=false o proveer evidencia literal; si no hay evidencia explícita, preferir matched=false.\n"
            "5) Si hay dudas, bajá score y confidence (nunca inventes faltantes)."
        ),
        expected_output="FitResult consistente y corregido.",
        agent=qa_checker,
        context=[score_task],
        output_pydantic=FitResult,
    )

    crew = Crew(
        agents=[scorer, qa_checker],
        tasks=[score_task, qa_task],
        process=Process.sequential,
        verbose=verbose,
    )
    crew.kickoff()
    return qa_task.output.pydantic


def run_scoring(
    profile_md: str, cv_base_md: str, job_posting_md: str, llm: str = "gpt-4o-mini", use_cached: bool = False
) -> Tuple[FitResult, JobPosting, CandidateProfile]:
    crew, parse_job, parse_candidate, score_fit, qa_fit = build_scoring_crew(llm=llm, verbose=True)

    crew.kickoff(
        inputs={
            "profile_md": profile_md,
            "cv_base_md": cv_base_md,
            "job_posting_md": job_posting_md,
        }
    )

    job: JobPosting = parse_job.output.pydantic
    candidate: CandidateProfile = parse_candidate.output.pydantic
    fit: FitResult = qa_fit.output.pydantic
    return fit, job, candidate
