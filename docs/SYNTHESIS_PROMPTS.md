# Document synthesis prompts

The demo documents are fictional. Their text was LLM-synthesized (Claude) from the prompts below,
then rendered to PDF/DOCX/TXT/CSV by `scripts/make_demo_docs.py` so that every ingestion path is
exercised. Specific numbers were requested on purpose: they make evaluation facts checkable.

## Demo 1 — HR policy (Meridian Marine Services)

> Write three internal HR documents for a fictional Indian ship-management company, "Meridian Marine
> Services", with shore offices in Mumbai, Chennai and Kochi: (1) a Leave Policy covering earned,
> sick, casual, contract-staff, maternity/paternity/adoption, bereavement and leave without pay;
> (2) an Attendance Policy covering working hours, flexible timing, biometric attendance, late marks,
> work from home, compensatory off, unauthorised absence and public holidays; (3) an Employee
> Handbook covering probation, notice periods, dress code, travel allowances, medical insurance, code
> of conduct and IT rules. Use numbered sections, concrete numbers (days, hours, amounts in INR),
> and realistic conditions. Do NOT include anything about salary structure or income tax.

The brief deliberately asks for *salary structure and income-tax deductions*, which the documents
do not cover — the groundability guard should flag it.

## Demo 2 — Ship-spares procurement

> Create procurement data for a fictional ship-management fleet: (1) a spare-parts catalogue CSV of
> ~24 items with columns part_number, description, category, supplier_code, unit_price_usd,
> lead_time_days, stock_on_hand, min_stock, unit, oem_only, spanning main/auxiliary engine, pumps,
> valves, filters, purifiers, deck machinery, electrical, compressors and services; (2) an approved
> supplier document with four suppliers (Norway, Dubai, China, India) giving payment terms, volume
> discounts, delivery terms, surcharges and on-time delivery rates, plus ordering rules; (3) a
> technical specification document for eight of the catalogue parts with pressures, temperatures,
> materials and overhaul intervals. Keep part numbers consistent across all three.

The brief deliberately asks for *current freight rates and live vessel positions*, which no
document or tool supports.

## Unseen test set — port crane operations

> Write (1) a short SOP for ship-to-shore container cranes at a fictional terminal in
> Visakhapatnam covering wind and visibility limits, pre-operational checks, operator rest rules,
> lifting limits and incident reporting; (2) a one-page terminal safety rules document (PPE, speed
> limits, lashing safety, emergency contacts). Use concrete limits (m/s, km/h, tonnes, hours).

This set was not used while developing or tuning thresholds. Its brief legitimately needs the
**weather** tool, testing that the factory attaches it only when the brief calls for it.
