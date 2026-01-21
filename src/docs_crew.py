from typing import Tuple, Dict, Any

from crewai import Agent, Task, Crew, Process

from .models import (
    JobPosting,
    CandidateProfile,
    FitResult,
    TailoredDocs,
    QAReview,
)


def build_docs_crew(llm: str = "gpt-4o-mini", verbose: bool = True):
    language_detector = Agent(
        role="Language Detector",
        goal="Detectar el idioma predominante del job posting (es/en) para generar documentos.",
        backstory=(
            "Actúas como router de idioma. Usas el texto completo del aviso para decidir si los documentos deben ser en español o inglés."
        ),
        llm=llm,
        verbose=verbose,
    )

    cv_tailor = Agent(
        role="CV Tailor",
        goal="Generar un CV adaptado al rol en el idioma target, sin inventar experiencia.",
        backstory=(
            "Eres conciso, priorizas evidencias reales. Reescribes y ordenas, pero nunca inventas hechos."
        ),
        llm=llm,
        verbose=verbose,
    )

    cover_letter_writer = Agent(
        role="Cover Letter Writer",
        goal="Escribir una carta de presentación alineada al rol en el idioma target, sin exagerar ni inventar.",
        backstory="Usas el perfil y FitResult para destacar encaje y motivación con tono profesional.",
        llm=llm,
        verbose=verbose,
    )

    apply_kit_builder = Agent(
        role="Apply Kit Builder",
        goal="Crear un resumen operativo (apply kit) para preparar la aplicación.",
        backstory="Estructuras la información en bullets claros, sin inventar datos.",
        llm=llm,
        verbose=verbose,
    )

    docs_qa = Agent(
        role="Docs QA",
        goal="Revisar CV, cover letter y apply kit para corregir claims no respaldados y contradicciones.",
        backstory="Prefieres eliminar o suavizar afirmaciones dudosas antes que inventar.",
        llm=llm,
        verbose=verbose,
    )

    detect_language = Task(
        description=(
            "Detectá el idioma predominante del job posting y el nivel de confianza.\n"
            "Devuelve: language es|en, confidence high|medium|low, rationale breve.\n"
            "Reglas: si el aviso está en español pero con términos técnicos en inglés => es. "
            "Si está en inglés con algunas palabras en español => en. "
            "Si está mixto, elige predominante y poné confidence=low.\n\n"
            "JOB_POSTING:\n{job_posting_md}"
        ),
        expected_output="{'language': 'es'|'en', 'confidence': 'high'|'medium'|'low', 'rationale': str}",
        agent=language_detector,
    )

    tailor_cv = Task(
        description=(
            "Generá un CV adaptado al puesto en el idioma que detecte la tarea Language Detector (context). Usa cv_base_md + CandidateProfile + keywords (FitResult.keywords + JobPosting.tech_stack).\n"
            "Reglas:\n"
            "1) No inventar experiencia ni años. Solo reordenar, seleccionar y reescribir con el mismo contenido factual.\n"
            "2) Incluir keywords relevantes de forma natural.\n"
            "3) Mantener aprox. 1 página en texto; sé conciso.\n"
            "4) Si el idioma target es en, traducir el CV; si es es, mantener español. Si base está en idioma contrario, traducir.\n"
            "5) Preservar datos duros (fechas, empresas, tecnologías) idénticos.\n"
            "Formato Markdown usando plantilla: Header (nombre | ubicación | email | teléfono | LinkedIn), Summary (2–3 líneas), Skills (bullets agrupados), "
            "Experience/Projects (3–5 items, 2–4 bullets cada uno), Education, Languages.\n\n"
            "CV_BASE_MD:\n{cv_base_md}\n\nPROFILE_MD:\n{profile_md}\n\nJOB_POSTING:\n{job_posting_md}\n\nFIT:\n{fit}\n\nCANDIDATE:\n{cand_struct}"
        ),
        expected_output="cv_md en Markdown.",
        agent=cv_tailor,
        context=[detect_language],
    )

    write_cover_letter = Task(
        description=(
            "Escribí una cover letter en el idioma detectado por Language Detector (context) usando JobPosting + CandidateProfile + FitResult.\n"
            "Reglas: 180–260 palabras (~150–220 si es español), 3–4 párrafos. No inventar ni exagerar. "
            "Referenciar 1–2 proyectos/experiencias reales del candidato. "
            "Tono profesional y directo, cierre con call-to-action.\n\n"
            "JOB_POSTING:\n{job_posting_md}\n\nFIT:\n{fit}\n\nCANDIDATE:\n{cand_struct}"
        ),
        expected_output="cover_letter_md en Markdown.",
        agent=cover_letter_writer,
        context=[detect_language],
    )

    build_apply_kit = Task(
        description=(
            "Crea apply_kit_md en el idioma detectado por Language Detector (context). Contenido:\n"
            "- Score del fit: incluye una línea inicial con 'Fit score: {fit.score}/100'.\n"
            "- Resumen del puesto (3 bullets)\n"
            "- Por qué encajo (3 bullets) usando FitResult.reasons\n"
            "- Gaps/riesgos (2-4 bullets)\n"
            "- Checklist para aplicar (link, datos, adaptar portfolio, etc.)\n"
            "- Preguntas para entrevista (5) + respuestas tipo STAR solo si hay evidencia; si no, deja preguntas sin respuesta.\n\n"
            "JOB_POSTING:\n{job_posting_md}\n\nFIT:\n{fit}\n\nCANDIDATE:\n{cand_struct}"
        ),
        expected_output="apply_kit_md en Markdown.",
        agent=apply_kit_builder,
        context=[detect_language],
    )

    qa_docs = Task(
        description=(
            "Revisá cv_md, cover_letter_md y apply_kit_md contra CandidateProfile y cv_base/profile. "
            "Detectá claims no respaldados (años, cargos, herramientas), contradicciones (idioma, graduación), errores de idioma, nombres mal copiados.\n"
            "Si hay problemas, devuelve versiones corregidas; si no, fixed_* = None y issues vacía. "
            "Ante duda, elimina la afirmación o suaviza en condicional. No inventes datos nuevos.\n\n"
            "CANDIDATE:\n{cand_struct}\n\nPROFILE_MD:\n{profile_md}\n\nCV_BASE_MD:\n{cv_base_md}\n\nJOB_POSTING:\n{job_posting_md}"
        ),
        expected_output="QAReview con issues y correcciones opcionales.",
        agent=docs_qa,
        context=[tailor_cv, write_cover_letter, build_apply_kit],
        output_pydantic=QAReview,
    )

    assemble_docs = Task(
        description=(
            "Arma TailoredDocs finales. Usa language/confidence del detector. "
            "Aplica correcciones del QA si existen; si no, usa los originales.\n"
            "Incluye changes_summary (5-10 bullets de qué se adaptó) y claims_risk (issues detectados o vacía).\n"
            "Si QAReview.fixed_* es None, deja el original. Si trae contenido, reemplaza.\n"
            "Devuelve TailoredDocs completo."
        ),
        expected_output="TailoredDocs completos.",
        agent=docs_qa,
        context=[detect_language, tailor_cv, write_cover_letter, build_apply_kit, qa_docs],
        output_pydantic=TailoredDocs,
    )

    crew = Crew(
        agents=[language_detector, cv_tailor, cover_letter_writer, apply_kit_builder, docs_qa],
        tasks=[detect_language, tailor_cv, write_cover_letter, build_apply_kit, qa_docs, assemble_docs],
        process=Process.sequential,
        verbose=verbose,
    )

    return crew, detect_language, tailor_cv, write_cover_letter, build_apply_kit, qa_docs, assemble_docs


def run_docs(
    profile_md: str,
    cv_base_md: str,
    job_posting_md: str,
    job_struct: JobPosting,
    cand_struct: CandidateProfile,
    fit: FitResult,
    llm: str = "gpt-4o-mini",
) -> TailoredDocs:
    (
        crew,
        detect_language,
        tailor_cv,
        write_cover_letter,
        build_apply_kit,
        qa_docs,
        assemble_docs,
    ) = build_docs_crew(llm=llm, verbose=True)

    crew.kickoff(
        inputs={
            "job_posting_md": job_posting_md,
            "profile_md": profile_md,
            "cv_base_md": cv_base_md,
            "job_struct": job_struct.model_dump(),
            "cand_struct": cand_struct.model_dump(),
            "fit": fit.model_dump(),
        }
    )

    tailored: TailoredDocs = assemble_docs.output.pydantic
    return tailored
