"""Generates the 10th knowledge-base document: terms & return policy of the (fictional) shop.

The text is written to match the ontology (products, manufacturers, price tiers, card payment)
and the EU documents (GDPR, Consumer Rights Directive, Sale of Goods Directive, Omnibus Directive).
Run: python scripts/make_store_policy_pdf.py
"""
from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "pdfs" / "eshop_terms_and_return_policy.pdf"

# Core PDF fonts are Latin-1 only, so the text uses "EUR" instead of the euro sign.
SECTIONS = [
    ("E-Shop Demo - Terms and Conditions, Returns and Privacy Policy", None),
    ("Note", "E-Shop Demo is a fictional online shop created for a university RAG project. "
             "Its product catalogue is described in the shop ontology (eshop-ontology.owl)."),
    ("1. About the shop",
     "E-Shop Demo sells electronics (smartphones, laptops, audio, home appliances) and clothing "
     "(footwear, shirts, pants) to consumers in the European Union. Featured brands are Apple, "
     "Samsung, Sony and Nike. Featured products include MacBook Pro 16, iPhone 15 Pro, AirPods Max, "
     "Samsung Galaxy S24 and Nike Air Max."),
    ("2. Prices and price tiers",
     "All prices are in EUR and include VAT. Products are grouped into price tiers: "
     "Budget Range (10 to 99 EUR), Mid Range (100 to 999 EUR) and Premium Range (1000 to 4999 EUR). "
     "When we announce a price reduction, we always show the lowest price applied during the "
     "30 days before the reduction, as required by the Omnibus Directive (EU) 2019/2161."),
    ("3. Payment methods",
     "We accept card payments (Visa, Mastercard) and bank transfer. Card payments are confirmed "
     "immediately; orders paid by bank transfer are shipped after the payment is received. "
     "We do not store full card numbers; card payments are processed by our payment provider."),
    ("4. Ordering and delivery",
     "An order is concluded when we confirm it by e-mail. We deliver to all EU member states. "
     "Standard delivery takes 2 to 5 working days and costs 4.90 EUR; delivery is free for orders "
     "above 100 EUR. Express delivery (next working day) costs 9.90 EUR."),
    ("5. Right of withdrawal (14 days)",
     "As a consumer you may withdraw from the purchase within 14 days without giving any reason. "
     "The period starts on the day you (or a person you name) receive the goods. To withdraw, send us "
     "a clear statement, for example using the model withdrawal form, to returns@eshop-demo.example. "
     "You may unpack and inspect the goods as you would in a shop; you are liable only for any "
     "diminished value resulting from handling beyond what is necessary to establish their nature "
     "and functioning. You must send the goods back within 14 days after notifying us and you bear "
     "the direct cost of returning them. We refund all payments, including the cost of standard "
     "delivery, within 14 days of receiving your withdrawal notice. We may withhold the refund until "
     "we have received the goods back or you have supplied proof of having sent them. We refund "
     "using the same payment method you used for the order. Exception: sealed goods that are not "
     "suitable for return for health protection or hygiene reasons cannot be returned once unsealed."),
    ("6. Legal guarantee and complaints",
     "All goods are covered by the legal guarantee of conformity for 24 months from delivery, in line "
     "with the Sale of Goods Directive (EU) 2019/771. If a product is defective, you may ask for repair "
     "or replacement free of charge; if that is impossible, you may ask for a price reduction or "
     "termination of the contract. Submit complaints to complaints@eshop-demo.example together with "
     "the order number. We resolve complaints within 30 days. The manufacturer's commercial warranty "
     "(for example Apple's one-year limited warranty) applies in addition to the legal guarantee and "
     "does not limit your statutory rights."),
    ("7. Personal data (GDPR)",
     "E-Shop Demo is the controller of the personal data you provide. We process your name, delivery "
     "address, e-mail, phone number and order history in order to perform the purchase contract "
     "(Article 6(1)(b) GDPR) and to meet our accounting obligations (Article 6(1)(c) GDPR). Marketing "
     "e-mails are sent only with your consent, which you can withdraw at any time. Order and invoice "
     "data are kept for 10 years as required by accounting law; customer account data are deleted "
     "within 30 days after you close your account. You have the right of access, rectification, "
     "erasure, restriction of processing, data portability and the right to object. Contact our data "
     "protection officer at privacy@eshop-demo.example. You may also lodge a complaint with your "
     "national data protection authority."),
    ("8. Cookies",
     "Strictly necessary cookies (shopping cart, login) are used without consent. Analytics and "
     "marketing cookies are stored only after you give consent in the cookie banner, in line with the "
     "ePrivacy Directive 2002/58/EC."),
    ("9. Customer reviews",
     "Product reviews can only be written by customers who bought the product in our shop. We do not "
     "publish fake reviews and we do not remove negative reviews."),
    ("10. Contact",
     "E-Shop Demo, customer service: support@eshop-demo.example, Monday to Friday 9:00-17:00 CET."),
]


def main() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    for heading, body in SECTIONS:
        pdf.set_font("Helvetica", "B", 15 if body is None else 12)
        pdf.multi_cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        if body:
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
