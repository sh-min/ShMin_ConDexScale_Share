"""Draw the actual network proposals and any certified S2 arm contacts."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


COLORS = {"base": "#1267a0", "lid": "#b85319"}
NAMES = {"base": "몸통", "lid": "뚜껑", "G": "그리퍼", "P": "팁"}
ANATOMY = {"thumb": "엄지", "index": "검지", "middle": "중지", "ring": "약지", "little": "소지", "palm": "손바닥"}


def read(path):
    return json.loads(path.read_text())


def representative(run, phases):
    first = None
    for phase in phases:
        path = run / f"{phase}.json"
        if not path.exists():
            continue
        rows = read(path)
        if not rows:
            continue
        if first is None:
            rank = min(r["source_proposal"]["pair_rank"] for r in rows)
            best = next(i for i, r in enumerate(rows) if r["source_proposal"]["pair_rank"] == rank)
            for i, entry in enumerate(rows):
                proposal = entry["source_proposal"]
                if proposal["pair_rank"] != rank:
                    continue
                jaws = [a for a in proposal["anchors"] if a["kind"] == "G"]
                if len(jaws) == 2 and all(np.dot(a["model_contact"]["normal_part"],
                                                  a["opposite_model_contact"]["normal_part"]) < -.99 for a in jaws):
                    best = i
                    break
            first = (phase, best, rows[best], None)
        eligible = []
        for index, row in enumerate(rows):
            for arm_set in (row.get("robot") or {}).get("assignments", []):
                if arm_set["feasible"]:
                    eligible.append((float(arm_set["certificate"]["rho"]), index, arm_set))
        if eligible:
            _, index, arm_set = max(eligible, key=lambda entry: entry[0])
            return phase, index, rows[index], arm_set
    if first is None:
        raise ValueError("No evaluated network proposals in the requested phases")
    return first


def mesh_view(ax, scene, poses):
    camera = np.array([-.87, 1.22, .73])
    camera /= np.linalg.norm(camera)
    right = np.cross([0, 0, 1], camera)
    right /= np.linalg.norm(right)
    projection = np.column_stack((right, np.cross(camera, right)))
    meshes = []
    for link, geometry in scene["links"].items():
        pose = poses[link]
        vertices = np.asarray(geometry["vertices_m"]) @ pose[:3, :3].T + pose[:3, 3]
        triangles = vertices[np.asarray(geometry["faces"])]
        meshes.append((link, triangles))
    xy = np.concatenate([t.reshape(-1, 3) for _, t in meshes]) @ projection
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    step = float(np.max(hi - lo)) / 850
    lo -= 3 * step
    size = np.ceil((hi + 3 * step - lo) / step).astype(int)
    width, height = size
    depth = np.full((height, width), -np.inf)
    normals = np.zeros((height, width, 3))
    parts = np.full((height, width), -1)
    image = np.ones((height, width, 3))
    for link_number, (link, triangles) in enumerate(meshes):
        color = np.array([.74, .82, .87]) if link == "base" else np.array([.92, .91, .88])
        for triangle in triangles:
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            if normal @ camera <= 0:
                continue
            normal /= np.linalg.norm(normal)
            projected = (triangle @ projection - lo) / step
            a, b, c = projected
            low = np.floor(projected.min(axis=0)).astype(int)
            high = np.ceil(projected.max(axis=0)).astype(int)
            xs = slice(low[0], high[0] + 1)
            ys = slice(low[1], high[1] + 1)
            x, y = np.meshgrid(np.arange(xs.start, xs.stop) + .5, np.arange(ys.start, ys.stop) + .5)
            # Interpolate the depth of every covered pixel to hide occluded surfaces.
            det = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
            if abs(det) < 1.e-10:
                continue
            u = ((b[1]-c[1])*(x-c[0]) + (c[0]-b[0])*(y-c[1])) / det
            v = ((c[1]-a[1])*(x-c[0]) + (a[0]-c[0])*(y-c[1])) / det
            w = 1 - u - v
            z = triangle @ camera
            local_depth = u*z[0] + v*z[1] + w*z[2]
            visible = (u >= 0) & (v >= 0) & (w >= 0) & (local_depth > depth[ys, xs])
            depth[ys, xs][visible] = local_depth[visible]
            normals[ys, xs][visible] = normal
            parts[ys, xs][visible] = link_number
            image[ys, xs][visible] = color * (.87 + .1 * normal[2])
    edge = np.zeros(parts.shape, dtype=bool)
    for dimension in (0, 1):
        neighbour_parts = np.roll(parts, 1, axis=dimension)
        neighbour_normals = np.roll(normals, 1, axis=dimension)
        edge |= ((parts != neighbour_parts) |
                 ((neighbour_parts >= 0) & (np.sum(normals * neighbour_normals, axis=2) < .99)))
    image[edge & (parts >= 0)] = [.45, .52, .56]
    ax.imshow(image, origin="lower", extent=(lo[0], lo[0]+width*step, lo[1], lo[1]+height*step))
    ax.set_xlim(lo[0] - .06*width*step, lo[0]+1.06*width*step)
    ax.set_ylim(lo[1] - .12*height*step, lo[1]+1.12*height*step)
    ax.set_aspect("equal")
    ax.margins(.16)
    ax.axis("off")
    return projection


def draw(run, phase=None):
    summary = read(run / "summary.json")
    mode = summary["proposal_source"]
    if mode != "frozen_condex_net1_net2":
        raise ValueError(f"Expected a frozen ConDex Net1/Net2 run, got {mode!r}")
    phases = [phase] if phase else [r["frame"] for r in summary["keyframes"]]
    phase, index, row, arm_set = representative(run, phases)
    scene_file = run / "target_scene.json"
    scene = read(scene_file if scene_file.exists() else run / "scene.json")
    frame = next(f for f in scene["keyframes"] if f["name"] == phase)
    poses = {"base": np.eye(4), "lid": np.array(frame["base_from_lid"])}
    proposal = row["source_proposal"]
    anchors = proposal["anchors"]
    contacts = row["refinement"].get("contacts", []) if arm_set else []
    font = Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    fig = plt.figure(figsize=(12, 6), facecolor="white")
    fig.text(.05, .92, "S2 상자 열기  |  Net1과 Net2가 예측한 접촉점", size=22, weight="bold", color="#172e3c")
    fig.text(.05, .86, f"{phase}    뚜껑 각도 {np.degrees(frame['hinge_rad']):.1f}°"
             f"    몸통·뚜껑 후보 조합 {proposal['pair_rank']}순위    도구 배정 후보 {index + 1}번",
             size=11, color="#455665")
    ax = fig.add_axes([.025, .15, .49, .63])
    projection = mesh_view(ax, scene, poses)
    def project(link, point):
        T = poses[link]
        return (T[:3, :3] @ point + T[:3, 3]) @ projection
    def dot_name(dot):
        return ("B" if dot["part"] == "base" else "L") + str(dot["contact_slot"] + 1)
    fig.text(.53, .77, "로봇팔 배정 통과" if arm_set else "제안 단계  |  이 시점의 로봇팔 배정 통과 0건",
             fontsize=15, weight="bold", color="#172e3c")
    scale = summary["source_to_target_scale"]
    roles = {}
    for slot, anchor in enumerate(anchors):
        link = anchor["link"]
        first = anchor["model_contact"]
        role = NAMES[anchor["kind"]]
        if arm_set:
            role += " " + arm_set["arms"][slot]
        if anchor["kind"] == "G":
            second = anchor["opposite_model_contact"]
            roles[dot_name(first)] = role + " A"
            roles[dot_name(second)] = role + " B"
            path = [project(link, np.asarray(dot["position_part_m"]) * scale) for dot in (first, second)]
            ax.plot(*np.asarray(path).T, color=COLORS[link], lw=1.1, ls="--", zorder=1000)
        else:
            roles[dot_name(first)] = role
        if arm_set:
            contact = contacts[slot]
            targets = [contact["position_local_m"]]
            if "opposite_pad_local_m" in contact:
                targets.append(contact["opposite_pad_local_m"])
            for target in targets:
                ax.scatter(*project(link, np.asarray(target)), s=130, marker="D", facecolors="none",
                           edgecolors="#202e35", linewidths=1.5, zorder=1040)

    columns = [.53, .595, .655, .755, .885]
    for x, header in zip(columns, ("점", "링크", "Net2 점 ID", "Net1 그룹", "도구 배정안")):
        fig.text(x, .685, header, color="#55666e", size=10, weight="bold")
    dots = []
    for link in ("base", "lid"):
        for dot in proposal["model_contacts"][link]:
            name = dot_name(dot)
            xy = project(link, np.asarray(dot["position_part_m"]) * scale)
            dots.append((name, xy, link))
            ax.scatter(*xy, s=67, marker="o", facecolors=COLORS[link] if name in roles else "white",
                       edgecolors=COLORS[link], linewidths=1.2, zorder=1020)
            units = ", ".join(ANATOMY.get(s, s) for s in dot["group_units"])
            row_text = (name, NAMES[link], str(dot["point_index"]), units, roles.get(name, "미배정"))
            y = .615 - (len(dots) - 1) * .071
            for j, (x, value) in enumerate(zip(columns, row_text)):
                fig.text(x, y, value, fontsize=10.5, color=COLORS[link] if j == 0 else "#273f4b",
                         weight="bold" if j == 0 else "normal")

    # Spread labels in display coordinates so nearby surface points retain distinct IDs.
    fig.canvas.draw()
    screen = np.array([ax.transData.transform(xy) for _, xy, _ in dots])
    occupied = []
    for (name, xy, link), pixel in sorted(zip(dots, screen), key=lambda item: item[1][1]):
        offsets = [(dx, dy) for radius in (20, 36, 52) for dx, dy in
                   ((-radius, radius), (radius, radius), (-radius, -radius), (radius, -radius))]
        for off in offsets:
            center = pixel + np.asarray(off) * fig.dpi / 72
            if all(abs(center[0]-p[0]) > 26 or abs(center[1]-p[1]) > 18 for p in occupied + list(screen)):
                break
        occupied.append(center)
        ax.annotate(name, xy, xytext=off, textcoords="offset points", ha="center", va="center",
                    color=COLORS[link], fontsize=9, weight="bold", zorder=1060,
                    bbox=dict(boxstyle="round,pad=0.17", fc="white", ec="none", alpha=.94),
                    arrowprops=dict(arrowstyle="-", color=COLORS[link], linewidth=.7, shrinkB=3))

    fig.text(.05,.12,"색 원  도구 후보점       빈 원  미배정 접촉점       점선  같은 그리퍼의 두 패드",
             fontsize=10, color="#364b55")
    if arm_set:
        fig.text(.05,.067,"빈 마름모  해당 시점의 역기구학과 토크 검사를 통과한 접촉점", fontsize=10, color="#364b55")
    else:
        fig.text(.05,.067,"모델의 여섯 점을 모두 표시했습니다. 물체 뒤쪽의 점도 보입니다.", fontsize=10, color="#51616a")
    dest = run / f"learned_contacts_{phase}.png"
    fig.savefig(dest, dpi=160)
    plt.close(fig)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--phase", help="A phase present in the run")
    args = parser.parse_args()
    print(draw(args.run, args.phase))
