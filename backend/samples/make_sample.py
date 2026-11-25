"""Creates samples/travel-policy.pdf, a small fictional company policy used in the demo and the tests."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES = [
    (
        "Política de viajes y gastos — Acme S.A.",
        [
            "Esta política aplica a todo el personal que viaje por trabajo dentro o fuera del país.",
            "Los viajes deben ser aprobados por el responsable del área con al menos siete días de anticipación.",
            "Las reservas de vuelos y hoteles se hacen a través del área de Administración.",
        ],
    ),
    (
        "Viáticos",
        [
            "El viático diario para viajes nacionales es de 45.000 pesos y cubre comidas y traslados urbanos.",
            "Para viajes al exterior el viático diario es de 80 dólares estadounidenses.",
            "Los gastos de alcohol no son reembolsables bajo ningún concepto.",
        ],
    ),
    (
        "Rendición de gastos",
        [
            "Todos los gastos deben rendirse dentro de los diez días hábiles posteriores al regreso.",
            "Cada gasto debe tener su comprobante fiscal; sin comprobante no se reintegra.",
            "Los reintegros se pagan junto con el sueldo del mes siguiente.",
        ],
    ),
    (
        "Cancelaciones y cambios",
        [
            "Si un viaje se cancela, el empleado debe avisar a Administración dentro de las 24 horas.",
            "Las penalidades por cambios de pasaje causados por motivos personales corren por cuenta del empleado.",
        ],
    ),
]


def build(path: Path) -> Path:
    styles = getSampleStyleSheet()
    story = []
    for i, (title, paragraphs) in enumerate(PAGES):
        story.append(Paragraph(title, styles["Heading1"]))
        story.append(Spacer(1, 12))
        story += [Paragraph(p, styles["BodyText"]) for p in paragraphs]
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4).build(story)
    return path


if __name__ == "__main__":
    print(build(Path(__file__).with_name("travel-policy.pdf")))
