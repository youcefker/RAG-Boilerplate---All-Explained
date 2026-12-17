"""Regenerate data/scholarships_and_fees.pdf (the sample PDF used by the project)."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES = [
    ("Tuition Fees and Payment (practice dataset, fictional)", [
        "Annual tuition fees for the engineering degree are 2,500 euros for students from the European Union "
        "and 4,200 euros for other students. Fees can be paid in one payment in September or in three "
        "instalments in September, December and March.",
        "A late payment fee of 50 euros is applied when an instalment is more than 30 days late. "
        "A student whose fees are not paid by June 30 cannot register for the next year.",
        "Refunds: a student who leaves the school before October 31 is refunded 80% of the fees paid. "
        "No refund is possible after that date, except for medical reasons approved by the director.",
    ]),
    ("Scholarships", [
        "The school offers merit scholarships and social scholarships. Merit scholarships are awarded to "
        "students with a GPA of at least 15/20 in the previous year. They cover 50% of the tuition fees.",
        "Social scholarships depend on family income and are granted after review of the student's tax notice. "
        "They can cover up to 100% of the tuition fees. A student cannot hold both types of scholarship.",
        "Applications are submitted on the student portal between March 1 and April 30. Results are "
        "announced in early July. Scholarships must be renewed every year, and a scholarship holder who "
        "repeats a year loses the merit scholarship.",
        "Contact: the financial aid office, open Monday to Thursday, answers questions about fees and scholarships.",
    ]),
]

def main(path="data/scholarships_and_fees.pdf"):
    styles = getSampleStyleSheet()
    story = []
    for i, (title, paras) in enumerate(PAGES):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(title, styles["Heading1"]))
        for p in paras:
            story += [Paragraph(p, styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(path, pagesize=A4).build(story)
    print("written", path)

if __name__ == "__main__":
    main()
