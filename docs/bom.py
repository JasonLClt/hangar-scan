"""Build the BOM PDF (line items, sources, notes with cost justification) and
append the system write-up. Prices are estimates from public sources, not quotes.

    python docs/bom.py docs/writeup.md docs/BOM.pdf
"""
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

EUR = 1.1127   # USD per EUR, the rate used in the GMR sample BOM

# (group, item, make/model, qty, unit, low, high, basis, source, notes)
ITEMS = [
 ("AERIAL SCANNING (4 drones)", "Drone platform", "Freefly Systems Astro Max (NDAA) with Pilot Pro controller", 4, 28995, 26000, 28995, "list",
  "adorama.com (Astro Max, $28,995)",
  "Justification: open payload interface (Smart Dovetail) and 3.0 kg max payload; our payload is ~2.3 kg "
  "(scanner 1.15 kg, lidar 0.27 kg, compute, tilt servo, mount). The DJI Matrice 350 RTK was rejected: it only accepts "
  "certified DJI-SDK payloads and its single gimbal damper is limited to 960 g, below the scanner's 1150 g. Four drones "
  "scan the upper and side surfaces in parallel, which sets the time to full scan (20% of the score)."),
 ("AERIAL SCANNING (4 drones)", "Flight batteries", "Freefly SL8-Air 157 Wh (2 per flight + 2 spare per drone)", 16, 695, 695, 695, "list",
  "store.freeflysystems.com ($695)", "Two packs per flight. Modelled endurance with 2.3 kg payload ~24 min; a run uses < 15 min. Charge 90 min per pack on the SL8 fast charger."),
 ("AERIAL SCANNING (4 drones)", "Structured-light 3D scanner", "Photoneo MotionCam-3D L+", 4, 17500, 14000, 21000, "estimate",
  "kingbarcode.com (MotionCam-3D Color M+, $16,730) as basis",
  "Justification: scans in motion (up to 40 m/s, no motion blur), so drones fly through views without stopping; "
  "1.30-3.78 m range keeps a safe 2.5 m standoff from the aircraft; datasheet 1.5-2.05 mm accuracy and 0.40-0.55 mm noise "
  "(modelled 1.5x worse). A lidar cannot reach the 3 mm coverage criterion; a short-range scanner (0.5-1 m) would need "
  "3-6x more views and fly dangerously close. No public L+ price: basis is the M+ list price, +/-20%."),
 ("AERIAL SCANNING (4 drones)", "Drone lidar (SLAM, collision avoidance)", "Livox Mid-360", 4, 979, 749, 979, "list",
  "dronexl.co (Livox list $979); livoxtech.com ($749 launch)", "360 x 59 deg, 40 m at 10%. Mounted inverted: sees the floor (height, tilt) and walls for map-based localisation."),
 ("AERIAL SCANNING (4 drones)", "Onboard computer", "NVIDIA Jetson Orin NX 16GB kit (Waveshare)", 4, 969.99, 969.99, 1279.99, "distributor",
  "waveshare.com ($969.99)", "Runs lidar localisation at 1 Hz+ and buffers scanner frames (PoE)."),
 ("AERIAL SCANNING (4 drones)", "Scanner tilt actuator", "ROBOTIS DYNAMIXEL XM540-W270-T", 4, 482.89, 349.9, 482.89, "list",
  "robotis.us ($482.89)", "165 g. Pitch axis for the scanner; drone yaw gives heading. A 3-axis gimbal (Gremsy T7, 1.86 kg) would exceed the payload."),
 ("AERIAL SCANNING (4 drones)", "Scanner and lidar mount", "Custom fabrication (aluminium, vibration isolated)", 4, 800, 500, 1500, "estimate",
  "engineer estimate", "Machined plate on the Astro Smart Dovetail; one-off part."),
 ("GROUND SCANNING (2 rovers)", "Mobile robot", "Clearpath Robotics Husky A300 (base)", 2, round(22500 * EUR), round(20000 * EUR), round(27000 * EUR), "distributor",
  "generationrobots.com (EUR 27,000 incl. 20% VAT)",
  "Justification: stands on the floor, so its height, roll and pitch are known absolutely (the floor is the hangar map). "
  "Its scanner frames are the absolute reference for undersides (wings, belly, nacelles) that the roof lidars cannot see. "
  "100 kg payload carries the 2.6 m mast; 8 h battery. Real URDF and meshes from Clearpath are used in the simulation."),
 ("GROUND SCANNING (2 rovers)", "Telescoping mast", "Will-Burt internally wired pneumatic mast 3.3-10 (2.6 m, 45 kg)", 2, 4500, 3000, 7000, "estimate",
  "willburt.com (specs; price on quote)", "Puts the scanner 2.5 m above the floor, so wing undersides at 4-6 m are inside the 1.3-3.78 m scanner range."),
 ("GROUND SCANNING (2 rovers)", "Pan-tilt unit", "Teledyne FLIR PTU-5", 2, 3550, 3550, 4260, "distributor",
  "oemcameras.com ($3,550); movitherm.com ($4,260)", "2.2 kg top payload, 0.005 deg resolution: points the scanner at each underside view."),
 ("GROUND SCANNING (2 rovers)", "Structured-light 3D scanner", "Photoneo MotionCam-3D L+", 2, 17500, 14000, 21000, "estimate",
  "as above", "Same scanner as the drones: one calibration and noise model for all scans."),
 ("GROUND SCANNING (2 rovers)", "Rover lidar", "Livox Mid-360", 2, 979, 749, 979, "list", "as above", "Mounted upright: maps undersides and the free space below the object."),
 ("GROUND SCANNING (2 rovers)", "Onboard computer", "NVIDIA Jetson Orin NX 16GB kit (Waveshare)", 2, 969.99, 969.99, 1279.99, "distributor", "waveshare.com", ""),
 ("FIXED INFRASTRUCTURE", "Roof lidar (inverted, 12 m)", "Livox Mid-360", 4, 979, 749, 979, "list", "as above",
  "Justification: four $979 lidars replace an $18,000-per-unit 128-channel lidar. Mounted inverted 12 m above the floor at "
  "(+-18, +-16) m: they see 98% of the floor and nearly all the volume above 3 m (checked in simulation). They find the object, "
  "build the safe-flight map, and their returns (millions of points over the run) give the absolute anchor surface."),
 ("FIXED INFRASTRUCTURE", "Column lidar (upright, 5 m)", "Livox Mid-360", 4, 979, 749, 979, "list", "as above",
  "Justification: the Mid-360 sees from 52 deg below its horizontal to 7 deg above, so a roof mount is blind to anything taller "
  "than itself - a 787 fin reaches 17 m against a 12 m mount. Two of the same sensor mounted upright on opposite columns at 5 m "
  "point that same band upward. In simulation they lift coverage of the aircraft above 10 m from 78% to 100%, for $1,958. "
  "Raising all the roof units instead would cost floor coverage, which fell from 98% to 89% at a 15 m mount."),
 ("FIXED INFRASTRUCTURE", "Lidar mounts", "Custom: 12 m drop rods from the roof truss (4), column brackets (4)", 8, 2000, 1200, 4000, "estimate",
  "engineer estimate", "Tentative estimate (structure). Mount poses are self-calibrated against the hangar STL to 1-2 mm, so the "
  "brackets need no precision; the four drop rods carry most of the cost."),
 ("FIXED INFRASTRUCTURE", "Floor fiducials", "AprilTag 36h11 floor decals, 160 mm, 1 m grid (5,760) + total-station survey", 1, 9000, 6000, 14000, "estimate",
  "engineer estimate", "Seen by the scanner's own texture camera; give absolute pose to frames that include floor (small objects, low views)."),
 ("FIXED INFRASTRUCTURE", "Drone docks", "Custom landing pads with SL8 fast chargers", 4, 1500, 1000, 2500, "estimate", "engineer estimate", "Surveyed positions: each robot starts from a known pose."),
 ("COMPUTE AND NETWORK", "Base station", "GPU workstation (planning, global adjustment, merge)", 1, 6000, 4000, 9000, "estimate", "engineer estimate", ""),
 ("COMPUTE AND NETWORK", "Wi-Fi access points", "Moxa AWK-3131A-US (or equivalent)", 4, 1000, 700, 1500, "estimate", "GMR sample BOM basis", "Four APs high on the walls."),
 ("SAFETY", "Wireless e-stop and geofence", "FORT Robotics Wireless E-Stop (or equivalent)", 1, 1500, 350, 3000, "estimate", "GMR sample BOM basis", ""),
]


def build(writeup_path, out_pdf):
    ss = getSampleStyleSheet()
    small = ParagraphStyle("s", parent=ss["Normal"], fontSize=7.2, leading=8.8)
    head = ParagraphStyle("h", parent=ss["Normal"], fontSize=7.4, leading=9, textColor=colors.white, fontName="Helvetica-Bold")
    doc = SimpleDocTemplate(out_pdf, pagesize=landscape(letter), leftMargin=0.45 * inch, rightMargin=0.45 * inch,
                            topMargin=0.5 * inch, bottomMargin=0.5 * inch,
                            title="Hangar Scan Challenge - BOM and system write-up")
    story = []
    total = sum(i[3] * i[4] for i in ITEMS)
    lo = sum(i[3] * i[5] for i in ITEMS)
    hi = sum(i[3] * i[6] for i in ITEMS)
    story.append(Paragraph("Hangar Scan Challenge - hardware bill of materials", ss["Title"]))
    story.append(Paragraph(f"Point estimate <b>${total:,.0f}</b> (range ${lo:,.0f} to ${hi:,.0f}). {len(ITEMS)} line items. "
                           f"Prices in USD; estimates from public sources, not quotes. EUR converted at {EUR} USD/EUR. "
                           "20 of the 20 allowed perception sensors: 6 MotionCam-3D L+ scanners, 14 Livox Mid-360 lidars "
                           "(one commercial product = one sensor).", ss["Normal"]))
    story.append(Spacer(1, 8))
    cols = ["Item", "Make and model", "Qty", "Unit price", "Range", "Extended", "Basis", "Source", "Notes"]
    rows = [[Paragraph(c, head) for c in cols]]
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2a37")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c8ced6"))]
    group = None
    for it in ITEMS:
        g, item, mm, q, u, l, h, basis, src, notes = it
        if g != group:
            group = g
            sub = sum(x[3] * x[4] for x in ITEMS if x[0] == g)
            rows.append([Paragraph(f"<b>{g}</b> - subtotal ${sub:,.0f}", small)] + [""] * 8)
            style += [("SPAN", (0, len(rows) - 1), (-1, len(rows) - 1)),
                      ("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#eef1f5"))]
        rows.append([Paragraph(item, small), Paragraph(mm, small), Paragraph(str(q), small), Paragraph(f"${u:,.0f}", small),
                     Paragraph(f"${l:,.0f}-{h:,.0f}", small), Paragraph(f"${q*u:,.0f}", small), Paragraph(basis, small),
                     Paragraph(src, small), Paragraph(notes, small)])
    rows.append([Paragraph("<b>Total</b>", small), "", "", "", Paragraph(f"${lo:,.0f}-{hi:,.0f}", small),
                 Paragraph(f"<b>${total:,.0f}</b>", small), "", "", ""])
    t = Table(rows, colWidths=[0.95, 1.4, 0.38, 0.6, 1.05, 0.68, 0.75, 1.2, 2.99], repeatRows=1)
    t._argW = [w * inch for w in t._argW]
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Excluded:</b> facility power and charging outlets, integration labour (software, commissioning), "
                           "transport, duties and tax. The hangar's own structure is not priced.", small))
    # write-up
    story.append(PageBreak())
    body = ParagraphStyle("wb", parent=ss["BodyText"], fontSize=9, leading=12)
    cell = ParagraphStyle("wc", parent=ss["Normal"], fontSize=8, leading=10)
    cellh = ParagraphStyle("wch", parent=cell, fontName="Helvetica-Bold")
    for block in open(writeup_path).read().split("\n\n"):
        b = block.strip()
        if not b:
            continue
        if b.startswith("# "):
            story.append(Paragraph(b[2:], ss["Title"]))
        elif b.startswith("## "):
            story.append(Spacer(1, 6))
            story.append(Paragraph(b[3:], ss["Heading2"]))
        elif b.startswith("|"):
            rows = [r.strip().strip("|").split("|") for r in b.split("\n") if r.strip().startswith("|")]
            rows = [r for r in rows if not set("".join(r).replace(" ", "")) <= set("-:")]
            data = [[Paragraph(c.strip(), cellh if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
            t = Table(data, repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b9c0ca")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef1f5")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            story.append(t)
            story.append(Spacer(1, 8))
        else:
            story.append(Paragraph(b.replace("\n", " "), body))
    doc.build(story)
    return total, lo, hi


if __name__ == "__main__":
    print(build(sys.argv[1], sys.argv[2]))
