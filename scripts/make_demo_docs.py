"""Synthesize the demo document folders (HR, ship spares, unseen port-ops test set).

The documents are fictional and were LLM-synthesized (see docs/SYNTHESIS_PROMPTS.md for the
prompts used); this script only renders that text into PDF / DOCX / TXT / CSV so that
every ingestion path is exercised. Run: python scripts/make_demo_docs.py
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import docx
import pymupdf as fitz

ROOT = Path(__file__).resolve().parent.parent / "examples"


def write_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    doc = fitz.open()
    page = doc.new_page()
    y = 60

    def line(text: str, size: float, bold: bool = False) -> None:
        nonlocal page, y
        font = "hebo" if bold else "helv"
        width = 480
        # crude wrap
        words, cur = text.split(), ""
        rows = []
        for w in words:
            if fitz.get_text_length(cur + " " + w, fontname=font, fontsize=size) > width:
                rows.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        rows.append(cur)
        for r in rows:
            if y > 780:
                page = doc.new_page()
                y = 60
            page.insert_text((60, y), r, fontname=font, fontsize=size)
            y += size * 1.45

    line(title, 16, True)
    y += 8
    for head, body in sections:
        y += 6
        line(head, 12, True)
        for para in body.strip().split("\n\n"):
            line(" ".join(para.split()), 10)
            y += 4
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)


def write_docx(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    d = docx.Document()
    d.add_heading(title, 0)
    for head, body in sections:
        d.add_heading(head, 1)
        for para in body.strip().split("\n\n"):
            d.add_paragraph(" ".join(para.split()))
    path.parent.mkdir(parents=True, exist_ok=True)
    d.save(path)


def write_txt(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    out = [title, "=" * len(title), ""]
    for head, body in sections:
        out += [head, "-" * len(head)] + [" ".join(p.split()) + "\n" for p in body.strip().split("\n\n")]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")


# =============================================================================
# DEMO 1 - HR policy assistant (Meridian Marine Services, fictional)
# =============================================================================
LEAVE = [
    ("1. Purpose and Applicability", """This Leave Policy applies to all permanent shore-based employees of Meridian Marine Services
    Pvt. Ltd. working at the Mumbai head office and the Chennai and Kochi branch offices. Seafarers on articles are governed by
    their Collective Bargaining Agreement and are not covered by this policy. Contract staff are covered only by Section 6."""),
    ("2. Leave Year", """The leave year runs from 1 April to 31 March. Leave balances are credited monthly on the first working
    day of each month."""),
    ("3. Earned Leave (Annual Leave)", """Every permanent employee earns 18 days of earned leave per leave year, credited at
    1.5 days per completed month of service. Employees in their probation period of 6 months accrue earned leave but may only
    avail it after confirmation.

    Earned leave must be applied for at least 7 calendar days in advance through the HR portal, except in emergencies.
    A maximum of 30 days of unused earned leave may be carried forward to the next leave year. Any balance above 30 days lapses on
    31 March. Employees may encash up to 15 days of earned leave once per leave year, at the basic salary rate."""),
    ("4. Sick Leave", """Employees are entitled to 10 days of paid sick leave per leave year. Sick leave cannot be carried forward
    and cannot be encashed. A medical certificate from a registered medical practitioner is required for sick leave of more than
    2 consecutive days. Sick leave taken on the day before or after a public holiday also requires a medical certificate."""),
    ("5. Casual Leave", """Employees receive 6 days of casual leave per leave year for personal matters. Casual leave cannot be
    combined with earned leave and may not exceed 3 consecutive days at a time. Unused casual leave lapses at the end of the year."""),
    ("6. Contract Staff", """Contract staff with a contract of 6 months or more earn 1 day of leave per completed month of service.
    They are not eligible for encashment or carry forward."""),
    ("7. Maternity, Paternity and Adoption Leave", """Female employees are entitled to 26 weeks of paid maternity leave for the
    first two children and 12 weeks for the third child onwards, as per the Maternity Benefit Act. Male employees are entitled to
    10 working days of paid paternity leave, to be taken within 3 months of the child's birth. Employees adopting a child below
    3 months of age receive 12 weeks of adoption leave."""),
    ("8. Bereavement Leave", """Employees may take up to 5 working days of paid bereavement leave on the death of an immediate
    family member (spouse, child, parent, sibling or parent-in-law)."""),
    ("9. Leave Without Pay", """Leave without pay (LWP) of up to 60 days may be approved by the Head of Department and HR Manager
    once all other leave balances are exhausted. LWP beyond 60 days requires approval from the Director - Human Resources."""),
    ("10. Contacts", """Questions on this policy should be sent to hr.helpdesk@meridianmarine.example or raised on the HR portal.
    The policy owner is the HR Manager, Mumbai."""),
]

ATTENDANCE = [
    ("1. Working Hours", """Standard office hours are 9:30 AM to 6:00 PM, Monday to Friday, with a 45-minute lunch break. The second
    and fourth Saturdays are working days for the Operations and Crewing departments only, from 9:30 AM to 1:30 PM."""),
    ("2. Flexible Timing", """Employees may start work at any time between 8:30 AM and 10:30 AM provided they complete 8 hours and
    30 minutes in the office, including the lunch break. Core hours, when all staff must be present, are 10:30 AM to 4:30 PM."""),
    ("3. Recording Attendance", """Attendance is recorded with the biometric system at the office entrance. Employees must punch in on
    arrival and punch out when leaving. Missing punches must be regularised on the HR portal within 3 working days, with
    manager approval."""),
    ("4. Late Arrival", """Arriving after 10:30 AM is recorded as a late mark. Three late marks in a calendar month result in a deduction
    of half a day of casual leave. If no casual leave is available, half a day of earned leave is deducted instead."""),
    ("5. Work From Home", """Employees whose role permits it may work from home for up to 2 days per week with prior approval from their
    reporting manager. Work from home is not permitted during the probation period. Employees working from home must remain
    reachable on phone and Microsoft Teams during core hours."""),
    ("6. Overtime and Compensatory Off", """Employees in grades G1 to G3 who work on a weekly off or a public holiday at the
    request of their manager receive one day of compensatory off, which must be availed within 60 days. Compensatory off cannot
    be encashed. Employees in grade G4 and above are not eligible for compensatory off."""),
    ("7. Unauthorised Absence", """Absence without approval for 3 or more consecutive working days is treated as unauthorised absence.
    HR will issue a written notice; absence continuing for 8 consecutive working days may lead to disciplinary action
    under the Code of Conduct."""),
    ("8. Public Holidays", """The company observes 12 public holidays per calendar year. The holiday list is published by HR in December
    for the following year and differs between the Mumbai, Chennai and Kochi offices."""),
]

HANDBOOK = [
    ("Welcome", """Welcome to Meridian Marine Services. We provide ship management, crewing and technical services to more than 60
    vessels. This handbook summarises the key rules for shore-based staff. Where the handbook and a specific policy differ,
    the specific policy prevails."""),
    ("Probation and Confirmation", """New employees serve a probation period of 6 months. The reporting manager completes a
    confirmation review in the final month of probation. Probation can be extended once by up to 3 months."""),
    ("Notice Period", """During probation the notice period is 15 days on either side. After confirmation the notice period is
    60 days for grades G1 to G3 and 90 days for grade G4 and above. Earned leave cannot be used to shorten the notice period."""),
    ("Dress Code", """Business casual is the standard dress code from Monday to Thursday. Fridays are casual. Staff visiting vessels or
    shipyards must wear safety shoes, a helmet and a high-visibility vest supplied by the company."""),
    ("Travel and Expenses", """Business travel must be pre-approved on the travel portal. Domestic air travel is in economy class for all
    grades. The daily meal allowance for domestic travel is INR 1,200 for grades G1 to G3 and INR 1,800 for G4 and above. Expense
    claims must be submitted within 30 days of returning, with original receipts."""),
    ("Medical Insurance", """All permanent employees are covered by a group medical insurance policy with a sum insured of
    INR 5,00,000 per family per year, covering the employee, spouse and up to two children. Parents may be added at the
    employee's cost."""),
    ("Code of Conduct and Grievances", """Employees must avoid conflicts of interest and must not accept gifts worth more than INR 2,000
    from suppliers or clients. Grievances can be raised with the reporting manager, with HR, or confidentially through the
    ethics helpline at ethics@meridianmarine.example. Complaints of sexual harassment are handled by the Internal Committee
    under the POSH Act."""),
    ("IT and Data", """Company laptops must not be used to store personal files. Passwords must be changed every 90 days. Loss of a
    laptop or phone must be reported to IT within 24 hours."""),
]

HR_BRIEF = """I need an assistant that answers HR policy questions for the shore staff of Meridian Marine Services - things like
earned leave, sick leave, carry-forward and encashment, attendance and late marks, work from home, notice periods, travel
allowances and medical insurance. It should also answer questions about salary structure and income-tax deductions on payroll.
Users are office employees in Mumbai, Chennai and Kochi; they want quick, accurate answers with the policy reference so they can
check it. It must not give legal advice or reveal anything about individual employees."""

# =============================================================================
# DEMO 2 - Ship-spares procurement assistant (fictional catalogue & suppliers)
# =============================================================================
SUPPLIERS = [
    ("1. Approved Supplier List - Overview", """This document lists the approved spare parts suppliers for the Meridian managed fleet,
    with commercial terms negotiated for the 2026 contract year. Purchase orders must only be placed with suppliers listed here
    unless the Technical Superintendent approves a one-off vendor."""),
    ("2. Nordic Marine Parts AS (supplier code NMP)", """Located in Bergen, Norway. Specialises in main engine and auxiliary engine
    spares for MAN and Wartsila engines. Payment terms: 45 days from invoice. Volume discount of 5% on orders above USD 10,000
    and 8% on orders above USD 25,000. Delivery is Ex Works Bergen; standard lead times are listed in the catalogue.
    Contact: orders@nordicmarineparts.example."""),
    ("3. Gulf Ship Supply LLC (supplier code GSS)", """Located in Jebel Ali, Dubai. Supplies pumps, valves, filters and general
    engine-room consumables. Payment terms: 30 days from invoice. Flat 3% discount on all orders above USD 5,000. Offers delivery
    to vessel (DAP) at Jebel Ali and Fujairah at no extra cost for orders above USD 2,000. Emergency supply within 24 hours at
    Jebel Ali for a 15% surcharge."""),
    ("4. Shanghai Hengtai Marine Equipment Co. (supplier code SHM)", """Located in Shanghai, China. Supplies deck machinery spares,
    hydraulic components and purifier parts at competitive prices. Payment terms: 30% advance, 70% before shipment. No volume
    discounts. Minimum order value USD 1,500. Typical sea-freight transit to Singapore is 10 days, to Mumbai 18 days."""),
    ("5. Kochi Marine Engineering Works (supplier code KME)", """Located in Kochi, India. Supplies electrical spares, motors,
    and fabricated items, and provides in-house reconditioning of pumps. Payment terms: 60 days from invoice for Indian entities.
    5% discount for orders above INR 5,00,000. Supplies within India carry 18% GST."""),
    ("6. Ordering Rules", """Orders above USD 15,000 require three competitive quotations unless the part is OEM-only. Orders above
    USD 50,000 require approval from the Fleet Technical Manager. Critical spares listed in the Planned Maintenance System must be
    reordered when stock falls to the minimum level shown in the catalogue."""),
    ("7. Supplier Performance", """Suppliers are rated quarterly on on-time delivery, quality and documentation. The 2025 on-time
    delivery rates were: NMP 94%, GSS 97%, SHM 86%, KME 91%. A supplier rated below 85% for two consecutive quarters is placed
    on probation."""),
]

SPECS = [
    ("Fuel Injection Valve FIV-6L32 (part NMP-1104)", """Compatible with Wartsila 6L32 auxiliary engines. Opening pressure
    480 bar. Nozzle with 10 holes of 0.42 mm. Recommended overhaul interval 2,000 running hours; replacement interval
    12,000 running hours. Weight 3.2 kg."""),
    ("Cylinder Liner Seal Kit (part NMP-2210)", """For MAN B&W S50MC-C main engines. Kit contains 4 O-rings in FKM (Viton) rated to
    200 deg C, and 1 copper sealing ring. One kit is required per cylinder overhaul. Shelf life 5 years if stored below 25 deg C."""),
    ("Centrifugal Pump Mechanical Seal (part GSS-3050)", """Fits Shinko SVS and Naniwa FCA series sea-water cooling pumps with 35 mm
    shaft. Silicon carbide versus carbon faces, EPDM elastomers. Maximum pressure 16 bar, maximum temperature 120 deg C."""),
    ("Fuel Oil Filter Element 25 micron (part GSS-4120)", """For Boll & Kirch 6.48 automatic filters. Filtration rating 25 micron,
    stainless steel mesh, back-flushable. Replace after 8,000 running hours or when differential pressure exceeds 0.8 bar after
    back-flushing."""),
    ("Purifier Bowl Disc Stack (part SHM-5402)", """For Alfa Laval MOPX 207 separators. Stainless steel AISI 316, 92 discs per stack.
    Inspect every 4,000 running hours. Supplied as a complete stack only."""),
    ("Hydraulic Motor for Mooring Winch (part SHM-6110)", """Radial piston motor, displacement 2,500 cc/rev, maximum working
    pressure 250 bar, maximum speed 120 rpm. Compatible with Hengtai HMW-30 mooring winches."""),
    ("Electric Motor 15 kW IE3 (part KME-7015)", """Three-phase 440 V 60 Hz, 1,760 rpm, IP56 marine duty, insulation class F,
    frame size 160L. Type approved by DNV. Weight 108 kg."""),
    ("Air Compressor Valve Kit (part KME-7302)", """For Sperre HL2/77 starting air compressors. Contains 1 suction valve, 1
    delivery valve and gaskets. Overhaul every 2,000 running hours."""),
]


def spare_catalogue_rows() -> list[dict]:
    rng = random.Random(7)
    base = [
        ("NMP-1104", "Fuel Injection Valve FIV-6L32", "Auxiliary engine", "NMP", 1850.00, 21),
        ("NMP-1105", "Fuel Injection Pump Plunger 6L32", "Auxiliary engine", "NMP", 2420.00, 28),
        ("NMP-2210", "Cylinder Liner Seal Kit S50MC-C", "Main engine", "NMP", 640.00, 14),
        ("NMP-2215", "Piston Ring Set S50MC-C", "Main engine", "NMP", 3150.00, 35),
        ("NMP-2230", "Exhaust Valve Spindle S50MC-C", "Main engine", "NMP", 7800.00, 42),
        ("NMP-2241", "Turbocharger Nozzle Ring TCA55", "Main engine", "NMP", 9400.00, 56),
        ("GSS-3050", "Centrifugal Pump Mechanical Seal 35mm", "Pumps", "GSS", 385.00, 5),
        ("GSS-3051", "Pump Impeller Bronze 250mm", "Pumps", "GSS", 1120.00, 10),
        ("GSS-3060", "Gate Valve DN100 PN16", "Valves", "GSS", 455.00, 7),
        ("GSS-3061", "Butterfly Valve DN150 Wafer", "Valves", "GSS", 520.00, 7),
        ("GSS-4120", "Fuel Oil Filter Element 25 micron", "Filters", "GSS", 210.00, 3),
        ("GSS-4125", "Lube Oil Filter Element 10 micron", "Filters", "GSS", 185.00, 3),
        ("GSS-4130", "Sea Water Strainer Basket DN200", "Filters", "GSS", 330.00, 6),
        ("SHM-5402", "Purifier Bowl Disc Stack MOPX207", "Purifiers", "SHM", 2650.00, 30),
        ("SHM-5410", "Purifier Gear Wheel Set MOPX207", "Purifiers", "SHM", 980.00, 30),
        ("SHM-6110", "Hydraulic Motor Mooring Winch HMW-30", "Deck machinery", "SHM", 5600.00, 45),
        ("SHM-6120", "Hydraulic Hose Assembly 1in 3m", "Deck machinery", "SHM", 95.00, 20),
        ("SHM-6130", "Windlass Brake Lining Set", "Deck machinery", "SHM", 740.00, 25),
        ("KME-7015", "Electric Motor 15kW IE3 440V", "Electrical", "KME", 1980.00, 12),
        ("KME-7022", "Contactor 95A 440V Coil", "Electrical", "KME", 165.00, 4),
        ("KME-7030", "Circuit Breaker MCCB 250A", "Electrical", "KME", 610.00, 9),
        ("KME-7302", "Air Compressor Valve Kit HL2/77", "Compressors", "KME", 720.00, 10),
        ("KME-7310", "Air Compressor Piston Ring Set HL2/77", "Compressors", "KME", 410.00, 10),
        ("KME-7400", "Pump Reconditioning Service (per pump)", "Services", "KME", 850.00, 15),
    ]
    rows = []
    for pn, desc, cat, sup, price, lead in base:
        stock = rng.randint(0, 12)
        rows.append({"part_number": pn, "description": desc, "category": cat, "supplier_code": sup,
                     "unit_price_usd": f"{price:.2f}", "lead_time_days": lead, "stock_on_hand": stock,
                     "min_stock": rng.choice([2, 2, 3, 4]), "unit": "set" if "Set" in desc or "Kit" in desc else "pcs",
                     "oem_only": "yes" if sup == "NMP" else "no"})
    return rows


SPARES_BRIEF = """Build a procurement assistant for our fleet purchasing team. It should help buyers find spare parts in the
catalogue by part number or description, tell them price, lead time and stock, compare supplier terms (payment terms, discounts,
delivery), work out order totals including discounts, and explain technical specifications of parts so they order the right item.
It should also tell them current freight rates and live vessel positions. Users are purchasers and technical superintendents.
Keep answers short and exact, always cite the source, and never invent prices or part numbers."""

# =============================================================================
# UNSEEN TEST SET - port terminal crane operations (never used during development tuning)
# =============================================================================
CRANE_SOP = [
    ("1. Scope", """This SOP covers ship-to-shore (STS) container gantry cranes at Berth 4 and Berth 5 of the Harbourline Container
    Terminal, Visakhapatnam. It applies to crane operators, signallers (banksmen) and shift supervisors."""),
    ("2. Wind Limits", """Crane operations must stop when the sustained wind speed at boom height exceeds 20 m/s (72 km/h) or gusts
    exceed 25 m/s (90 km/h). Above 20 m/s the boom must be raised and the crane parked and secured with storm pins and tie-downs.
    When the forecast predicts winds above 15 m/s, the shift supervisor must brief operators at the start of shift."""),
    ("3. Visibility and Rain", """Operations are suspended when visibility at the quay falls below 100 metres. In heavy rain above
    20 mm per hour, the supervisor decides whether to continue; lashing teams must not work on deck during lightning."""),
    ("4. Pre-operational Checks", """Before each shift the operator must test the emergency stop, the anti-collision system, the
    hoist limit switches and the spreader twistlock indicators, and record results in the crane logbook. A crane with a failed
    emergency stop must not be used."""),
    ("5. Shift and Rest", """A crane operator may operate for a maximum of 4 hours continuously, followed by a break of at least 30
    minutes. The maximum shift length is 8 hours of operation within a 12-hour duty period."""),
    ("6. Lifting Limits", """The safe working load under the spreader is 50 tonnes; under the hook beam it is 65 tonnes. Twin-lift
    operations are permitted only for two 20-foot containers with a combined weight not exceeding 50 tonnes."""),
    ("7. Incident Reporting", """Any contact between the spreader and a vessel, container stack or person must be reported to the
    shift supervisor immediately and entered in the incident system within 2 hours."""),
]

PORT_SAFETY = [
    ("Personal Protective Equipment", """All persons on the quay must wear a safety helmet, safety shoes, and a high-visibility
    vest. Hearing protection is required within 10 metres of a running reefer stack."""),
    ("Speed Limits", """The speed limit for terminal tractors on the quay apron is 15 km/h, and 25 km/h on internal roads. Pedestrians
    must use marked walkways only."""),
    ("Lashing Safety", """Lashing crew must work in pairs and use fall protection when working at height above 2 metres. Lashing is
    prohibited when the crane is moving overhead."""),
    ("Emergency Contacts", """Terminal control room: extension 4000. Fire and emergency: extension 4111. First-aid room is located at
    Gate 2."""),
]

PORT_BRIEF = """We want an assistant for crane operators and shift supervisors at our container terminal in Visakhapatnam.
It should answer questions from the crane SOP and the port safety rules (wind and visibility limits, pre-shift checks,
rest breaks, lifting limits, PPE) and check the current weather and wind forecast for Visakhapatnam so supervisors can
decide whether crane operations can continue. It should not answer questions about wages or union matters."""


def main() -> None:
    hr = ROOT / "hr_policy"
    write_pdf(hr / "docs" / "leave_policy.pdf", "Meridian Marine Services - Leave Policy (Rev. 4, 2026)", LEAVE)
    write_pdf(hr / "docs" / "attendance_policy.pdf", "Meridian Marine Services - Attendance Policy (Rev. 2, 2026)", ATTENDANCE)
    write_docx(hr / "docs" / "employee_handbook.docx", "Meridian Marine Services - Employee Handbook", HANDBOOK)
    (hr / "brief.txt").write_text(HR_BRIEF.replace("\n", " ").strip() + "\n", encoding="utf-8")

    sp = ROOT / "ship_spares"
    (sp / "docs").mkdir(parents=True, exist_ok=True)
    rows = spare_catalogue_rows()
    with open(sp / "docs" / "spare_parts_catalogue.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_pdf(sp / "docs" / "supplier_information.pdf", "Approved Spare Parts Suppliers - 2026 Contract Terms", SUPPLIERS)
    write_pdf(sp / "docs" / "product_specifications.pdf", "Spare Parts - Technical Specifications", SPECS)
    (sp / "brief.txt").write_text(SPARES_BRIEF.replace("\n", " ").strip() + "\n", encoding="utf-8")

    ut = ROOT / "unseen_port_ops"
    write_txt(ut / "docs" / "crane_operations_sop.txt", "Harbourline Container Terminal - STS Crane Operations SOP", CRANE_SOP)
    write_docx(ut / "docs" / "port_safety_rules.docx", "Harbourline Terminal Safety Rules", PORT_SAFETY)
    (ut / "brief.txt").write_text(PORT_BRIEF.replace("\n", " ").strip() + "\n", encoding="utf-8")
    print("Demo inputs written under", ROOT)


if __name__ == "__main__":
    main()
