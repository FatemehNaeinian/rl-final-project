"""Create the report from verified local evidence, using python-docx."""
import csv
import json
import statistics as st
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"results"
doc=Document()
section=doc.sections[0]
section.left_margin=section.right_margin=section.top_margin=section.bottom_margin=Inches(1)
section.page_width,section.page_height=Inches(8.5),Inches(11)
for key,size in (("Normal",12),("Title",18),("Heading 1",15)):
    style=doc.styles[key]
    style.font.name="Times New Roman"
    style.font.size=Pt(size)
    style.font.color.rgb=RGBColor(0,0,0)
    fmt=style.paragraph_format
    fmt.line_spacing=1.1
    fmt.space_after=Pt(6)
    fmt.space_before=Pt(7 if key=="Heading 1" else 0)
    fonts=style.element.get_or_add_rPr().rFonts
    for att in ("asciiTheme","hAnsiTheme","eastAsiaTheme","cstheme"):
        fonts.attrib.pop(qn("w:"+att),None)
    for att in ("ascii","hAnsi","eastAsia","cs"):
        fonts.set(qn("w:"+att),"Times New Roman")
for bottom in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
    bottom.set(qn("w:val"),"nil")
doc.core_properties.author="Grishma Balgi"
doc.core_properties.title="MPPI navigation on procedural MetaDrive roads"


def read(name):
    with (R/name).open(encoding="utf-8") as f: return list(csv.DictReader(f))


def table(head,rows,widths):
    t=doc.add_table(rows=0,cols=len(head))
    t.autofit=False
    for col,w in zip(t.columns,widths): col.width=Inches(w)
    for i,values in enumerate([head,*rows]):
        row=t.add_row()
        if not i: row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for j,(cell,value,width) in enumerate(zip(row.cells,values,widths)):
            cell.width=Inches(width)
            p=cell.paragraphs[0]
            p.paragraph_format.space_after=Pt(3)
            p.paragraph_format.space_before=Pt(2)
            run=p.add_run(str(value))
            run.font.size=Pt(11)
            run.bold=i==0
            if i==0:
                sh=OxmlElement("w:shd");sh.set(qn("w:fill"),"E1E6EB");cell._tc.get_or_add_tcPr().append(sh)
    borders=OxmlElement("w:tblBorders")
    for side in ("top","bottom","insideH"):
        line=OxmlElement("w:"+side)
        for k,v in {"val":"single","sz":"4","color":"D9D9D9"}.items():line.set(qn("w:"+k),v)
        borders.append(line)
    t._tbl.tblPr.append(borders)


def text(s): doc.add_paragraph(s)
def title(s): doc.add_paragraph(s,"Title")
def head(s): doc.add_paragraph(s,"Heading 1")
def page(s): doc.add_page_break();title(s)
def equations(s):
    p=doc.add_paragraph()
    p.paragraph_format.left_indent=Inches(.18)
    p.add_run(s).font.name="Cambria Math"


with (ROOT / "results/val/end/by_density.csv").open(encoding="utf-8") as fp:
    validation = list(csv.DictReader(fp))
freeze = json.loads((ROOT / "results/val/end/frozen.json").read_text())
chosen = freeze["selected"]
assert len(validation) == 4 and all(int(r["episodes"]) == 100 for r in validation)
wins = sum(int(r["collision_free_goals"]) for r in validation)
traffic_wins = sum(int(r["collision_free_goals"]) for r in validation if float(r["density"]) > 0)
title("Frozen MPPI validation on procedural MetaDrive roads")
text("Grishma Balgi")
text(f"The frozen controller reached the destination collision-free in {wins} of 400 validation episodes and {traffic_wins} of 300 episodes with moving traffic. Each seed from 800 through 899 was evaluated at traffic densities 0, 0.05, 0.10 and 0.20 on three-block roads with a 100 s limit.")
head("Validation outcomes by traffic density")
table(["Density", "Goals / 100", "Vehicle crashes", "Road exits", "Timeouts", "Stalls", "Mean progress"],
      [[f'{float(r["density"]):.2f}', r["collision_free_goals"], r["vehicle_collisions"],
        r["road_departures"], r["timeouts"], r["stalls"], f'{float(r["mean_completion"]):.1%}']
       for r in validation], [.72, .84, 1.02, .83, .88, .72, 1.49])
text("A goal requires arrival without any collision. A stall flags an episode with at least one slow 10 s window and can precede arrival. Mean progress uses all episodes.")
head("Travel and decision time")
table(["Density", "Mean speed (m/s)", "Arrival (s)", "Mean / p95 / max (ms)", ">100 ms"],
      [[f'{float(r["density"]):.2f}', f'{float(r["mean_speed_m_s"]):.1f}',
        f'{float(r["mean_successful_time_s"]):.1f}',
        " / ".join(f'{float(r[k]):.1f}' for k in ("control_mean_ms","control_p95_ms","control_max_ms")),
        f'{float(r["control_over_100_pct"]):.4f}%'] for r in validation], [.65,1.2,1.0,2.55,1.1])
text("Mean speed includes waiting. Arrival time averages successful runs. Timings pool individual controller calls on the evaluation machine with two concurrent workers. They exclude simulation and logging.")
text("Forty episodes from the ten selection seeds were reused after verifying the configuration, source fingerprint and saved traces. The other 360 were evaluated with the same frozen policy. The episode CSV identifies these 40 selection cases for paired comparisons.")

page("Prediction models and simulator physics")
text("We use world position x and y (m), heading Ïˆ (rad), forward speed v (m/s), normalized steering s and normalized throttle/brake b. Both commands lie in [âˆ’1, 1]. Primes denote the next decision. The time step h is 0.1 s. Both candidates advance position by forward Euler integration.")
equations("xâ€² = x + h v cos Ïˆ       yâ€² = y + h v sin Ïˆ")
head("Simple bicycle model")
equations("Ïˆâ€² = wrap(Ïˆ + h v tan(s Î´max)/L)\na = A max(b, 0) + 5 min(b, 0)       vâ€² = clip(v + h a, 0, 15)")
text("The controller reads wheelbase L and maximum steering Î´max from the ego vehicle. For the reference vehicle these are 2.46894 m and 40Â°. It estimates A = 4F/m from maximum engine force and mass at reset. Full braking is approximated by 5 m/sÂ². The footprint is 4.515 Ã— 1.852 m.")
head("Identified bicycle model tested inside MPPI")
equations("qâ€² = s       Ïˆâ€² = wrap(Ïˆ + h v tan(0.676749 q) / [L(1 + 0.00196098 vÂ²)])\na = 3.36408 max(b, 0) + 11.44525 min(b, 0) âˆ’ 0.0221552 v âˆ’ 0.415079\nvâ€² = max(0, v + h a)")
text("The fifth state q is the normalized steering command from the preceding decision. We used the published vehicle fit from team revision 8367d53 and evaluated the piecewise model directly in MPPI. Steering delay, longitudinal drag and speed-dependent understeer can change open-loop error and the actions preferred by the optimizer.")
head("Comparison with MetaDrive")
text("MetaDrive 0.4.3 applies front steering, engine forces and braking to a four-wheel Bullet vehicle with suspension, friction and rigid-body contact. One command spans five 0.02 s physics steps. Both bicycle models approximate the planar path and omit suspension travel, individual wheel loads and collision response. MPPI initializes the next prediction from the measured simulator state.")

page("MPPI objective and information access")
text("MPPI draws Gaussian perturbations around a warm-started command sequence and predicts the resulting routes. Deterministic route-following and braking candidates supplement exploration. Feasible candidates receive weights proportional to exp(âˆ’cost/temperature). The controller sends the first action, shifts the plan, and replans. If all candidates fail the predictive clearance test, it applies full braking.")
table(["Term or setting","Value used"],[
    ("Frozen sampling budget",f"{chosen['samples']} candidates, {chosen['horizon']} steps ({chosen['horizon']/10:g} s), replanning at 10 Hz"),
    ("Sampling distribution","Temperature 5, steering Ïƒ 0.12, throttle/brake Ïƒ 0.35, sampler seed zero per episode"),
    ("Position, heading, speed errors","24, 18 and 3 times squared errors"),
    ("Boundary and action costs","Lane excess 1500, action magnitude 0.2, change in steering 2, change in throttle/brake 0.2"),
    ("Collision and stop-line costs","100000 per overlapping footprint, 2000 times squared clearance shortfall, 100000 times squared stop-line crossing"),
    ("Following penalty","Weight 12. Desired gap = 2 m + 1.2 s Ã— speed + positive closing-speed stopping distance"),
    ("Footprint and uncertainty","0.8 m minimum predicted clearance, 0.2 m per side per second of lookahead"),
    ("Reference speed",f"{chosen['speed']:g} m/s maximum on clear straights. Curve reference uses 1.5 m/sÂ² lateral acceleration and 2.5 m/sÂ² braking lookahead.")],[2.1,4.4])
text("The cost also includes the nominal-command/perturbation cross term scaled by temperature and inverse noise variance. Traffic forecasts use constant turn rate estimated from previous headings (clipped to Â±0.8 rad/s). The junction-yield heuristic uses constant velocity. All active vehicles within 50 m provide current position, velocity, heading and footprint. Native route geometry and width supply the reference and road limits. These are privileged current states without occlusion. No future simulator trajectory or random draw is used.")

text("MPPI uses the simulatorâ€™s current position, velocity, heading, and dimensions for active vehicles within 50 m, together with route and lane geometry. PPO receives MetaDriveâ€™s 275-dimensional observation, which includes LiDAR and navigation features. We therefore interpret the results as a system-level comparison: differences in driving performance can reflect both the controller and the information available to it.")

page("Development and validation")
text("The paired development subset comprised seeds 200, 225, 250, 275 and 299 at all four densities. We first varied reference speed, then vehicle predictor, then horizon or sample count. The leading two development candidates and the corrected reference entered validation on seeds 800, 811, â€¦, 899. Ties used vehicle collisions, road departures, stalls, mean collision-free arrival time and computational workload, in that order.")
def candidate_rows(stage):
    groups = {}
    for row in read(("sweeps/dev/end/" if stage == "dev" else "sweeps/val/end/")+stage+"_selection_episodes.csv"):
        groups.setdefault(row["candidate"],[]).append(row)
    result = []
    for name, rows in groups.items():
        model, speed, horizon, samples = name.split("_")
        count = lambda key: sum(r[key]=="True" for r in rows)
        mean_ms = sum(float(r["control_mean_ms"])*int(r["steps"]) for r in rows)/sum(int(r["steps"]) for r in rows)
        result.append((" / ".join((model,speed[1:],horizon[1:],samples[1:])),
                       f'{count("collision_free_goal")}/{len(rows)}',count("vehicle_collision"),
                       count("road_departure"),f"{mean_ms:.1f}"))
    return result
table(["Model / m/s / H / K","Goals","Crashes","Road exits","Mean ms"],candidate_rows("dev"),[2.5,.9,.88,1.05,1.17])
text("At 8 m/s, 40 steps and 128 samples, the identified model achieved 17/20 collision-free goals and the simple model achieved 19/20. With the simple model, shortening the horizon to 20 steps gave 20/20. Increasing the sample count to 256 at 40 steps gave 16/20.")
head("Validation and selection")
table(["Model / m/s / H / K","Goals","Crashes","Road exits","Mean ms"],candidate_rows("validation"),[2.5,.9,.88,1.05,1.17])
text("The speed, model, horizon and sample count were candidates for selection. Cost weights, temperature, noise and clearance parameters remained fixed. The development and selection episode tables record outcomes, actual speeds and measured computation times for each candidate.")

page("Prediction accuracy and reset correction")
openloop=json.loads((R/"open_loop_rmse.json").read_text())
text("We initialized both predictors from identical measured states and replayed the same actions from the simple-model development drives. Each four-second window was disjoint. The one-, two- and four-second errors below are endpoint root-mean-square errors across the same windows. Collisions and stops within recorded windows are included.")
table(["Model","Time (s)","Windows","Position (m)","Heading (rad)","Speed (m/s)"],
    [[r["model"],r["seconds"],r["windows"],f"{r['position_m']:.3f}",f"{r['yaw_rad']:.3f}",f"{r['speed_m_s']:.3f}"] for r in openloop],
    [1.15,.69,.91,1.15,1.38,1.22])
head("Fresh environment per episode")
reset=json.loads((R/"reproduction/reset_check.json").read_text())
text(f"At seed 811 and density 0.20 the original controller timed out after {reset['earlier_steps']} steps in the earlier evaluator. With one fresh environment per episode it arrived in {reset['steps']} steps. Independent and post-intervening runs matched over every recorded driving variable. The initial road, route, ego and traffic fingerprints also matched. Each episode initializes a new sampler, nominal plan and history, then closes the simulator.")
head("Scenario matching")
text("On development seed 200, fresh PPO environment resets at all four densities matched the MPPI and MPC reference records for sampled road geometry, route checkpoints, initial ego state and initial traffic. Configuration and reset fingerprints are available in the repository.")
text("The full primary validation table is keyed by seed and density. Each episode has a JSON record with its scenario fingerprint, initial vehicle parameters and outcome, and an action trace with per-step measurements.")
long_roads = json.loads((R / "long_roads.json").read_text())
groups = long_roads["groups"]
replays = json.loads((R / "long_roads_200s.json").read_text())
extended = {g["blocks"]: g for g in replays["groups"]}
episodes = replays["episodes"]
page("Generalization to longer roads")
text("The frozen controller used an 8 m/s target, the simple bicycle model, a 20-step prediction horizon and 128 samples. At each road length we tested validation seeds 800, 822, 844, 866 and 899 at four traffic densities. We replayed all 40 five- and seven-block runs with a 200 s limit. Each replay reproduced the original actions and trajectory up to termination or the 100 s cutoff.")
head("Outcomes at 100 and 200 seconds")
rows = []
for g in groups:
    b = g["blocks"]
    subset = [r for r in episodes if r["blocks"] == b]
    def pair(short, long):
        return f"{short} / {long}" if subset else str(short)
    rows.append([b, f'{g["mean_route_m"]:.0f}', pair(g["goals"],sum(r["goal_by_200"] for r in subset)),
                 pair(g["crashes"],sum(r["collision"] for r in subset)),
                 pair(g["departures"],sum(r["road_departure"] for r in subset)),
                 pair(g["timeouts"],sum(r["timeout_at_200"] for r in subset)),
                 pair(f'{g["mean_completion_pct"]:.1f}%', f'{100*st.mean(r["progress_at_200_or_end"] for r in subset):.1f}%' if subset else "")])
text("Paired cells show 100 s / 200 s. Each row covers 20 episodes. The three-block reference shows its original 100 s results. Completion is the mean final route progress across all episodes.")
table(["Blocks","Mean route (m)","Collision-free goals","Crashes","Road exits","Timeouts","Mean completion"],rows,
      [.68,.85,1.05,.74,.72,.88,1.58])
head("Collision-free goals by traffic density")
density_rows = []
for g in groups:
    b = g["blocks"]
    counts = []
    for d,short in zip(long_roads["densities"],g["goals_by_density"]):
        wins = sum(r["goal_by_200"] for r in episodes if r["blocks"] == b and r["density"] == d)
        counts.append(f"{short} / {wins}" if b in extended else str(short))
    density_rows.append([b,*counts])
table(["Blocks","0.00","0.05","0.10","0.20"],density_rows,[.9,1.4,1.4,1.4,1.4])
text("Each density cell counts arrivals out of five layouts. Seven-block routes averaged 855 m, requiring an average of 8.55 m/s to finish in 100 s. This exceeds the straight-road target before allowing for curves and traffic.")
head("What happened to the 28 original timeouts?")
text("All 28 were still making progress near the 100 s cutoff. With more time, 7 of 9 five-block timeouts and 13 of 19 seven-block timeouts reached the goal collision-free. The median arrival time among these 20 runs was 123.7 s. Two vehicles collided after 100 s, one on each road length. The six remaining timeouts all occurred at density 0.20.")
text("Across the 40 longer-road runs, collision-free arrivals rose from 11 at 100 s to 31 at 200 s. The primary 400-episode validation benchmark on page 1 uses the 100 s limit. The longer-road summaries are available under results/val/long_roads in the repository.")
doc.save(ROOT/"Grishma_MPPI_Report.docx")
