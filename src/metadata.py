"""Domain metadata and class definitions for Galaxy10 DECaLS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class GalaxyClassInfo:
    id: int
    name: str
    short_name: str
    hubble_type: str
    color_hex: str
    description: str
    key_features: List[str]
    what_model_looks_for: str
    astrophysical_notes: str
    common_confusions: str


GALAXY_CLASSES: Dict[int, GalaxyClassInfo] = {
    0: GalaxyClassInfo(
        id=0,
        name="Disturbed Galaxies",
        short_name="Disturbed",
        hubble_type="Pec / Irr (disturbed)",
        color_hex="#e74c3c",
        description=(
            "Galaxies whose structure has been warped or disrupted by recent "
            "tidal interactions, gravitational flybys, or minor mergers."
        ),
        key_features=[
            "Asymmetric outer envelope or warped disk",
            "Off-center bright core or disrupted arms",
            "Faint tidal plumes or debris arcs",
        ],
        what_model_looks_for=(
            "asymmetric brightness profiles, warped outer edges, and irregular "
            "clumps departing from smooth elliptical or spiral symmetry"
        ),
        astrophysical_notes=(
            "Tidal forces from neighboring galaxies distort stars and gas, often "
            "triggering bursts of new star formation."
        ),
        common_confusions=(
            "Often confused with Merging Galaxies or Loose Spiral Galaxies when "
            "tidal distortion is mild or a companion sits just outside the frame."
        ),
    ),
    1: GalaxyClassInfo(
        id=1,
        name="Merging Galaxies",
        short_name="Merging",
        hubble_type="Pec (merger)",
        color_hex="#c0392b",
        description=(
            "Two or more galaxies actively colliding or overlapping, frequently "
            "connected by luminous tidal tails and bridges."
        ),
        key_features=[
            "Multiple bright galactic nuclei in close proximity",
            "Connecting luminous bridges or extended tidal tails",
            "Chaotic, overlapping star-forming regions",
        ],
        what_model_looks_for=(
            "dual/multiple bright cores, extended bridges of light between "
            "components, and strongly disturbed overlapping structures"
        ),
        astrophysical_notes=(
            "Major mergers can transform gas-rich spiral galaxies into massive "
            "elliptical galaxies over hundreds of millions of years."
        ),
        common_confusions=(
            "Sometimes confused with Disturbed Galaxies when the second galaxy "
            "is faint, heavily obscured, or already coalescing into a single core."
        ),
    ),
    2: GalaxyClassInfo(
        id=2,
        name="Round Smooth Galaxies",
        short_name="Round Smooth",
        hubble_type="E0 – E2",
        color_hex="#f39c12",
        description=(
            "Nearly circular, featureless elliptical galaxies with smooth radial "
            "light falloff and no visible spiral arms or prominent disk."
        ),
        key_features=[
            "Highly circular symmetry (low ellipticity)",
            "Smooth brightness gradient peaking at the center",
            "Predominantly warm, older stellar population (yellow-red tint)",
        ],
        what_model_looks_for=(
            "circularly symmetric radial brightness falloff, lack of sharp arm "
            "or edge textures, and uniform warm color distribution"
        ),
        astrophysical_notes=(
            "Round ellipticals host mostly older, cooler stars and little cold "
            "gas, resulting in minimal ongoing star formation."
        ),
        common_confusions=(
            "Frequently overlaps with In-between Round Smooth Galaxies because "
            "ellipticity forms a continuous spectrum from circular to elongated."
        ),
    ),
    3: GalaxyClassInfo(
        id=3,
        name="In-between Round Smooth Galaxies",
        short_name="In-between Smooth",
        hubble_type="E3 – E5",
        color_hex="#e67e22",
        description=(
            "Moderately elongated, smooth elliptical galaxies sitting between "
            "circular E0 and cigar-shaped E6/E7 morphologies."
        ),
        key_features=[
            "Oval (moderately elliptical) smooth light profile",
            "No distinct spiral arms, dust lanes, or sharp edges",
            "Uniform warm orange-yellow glow across the halo",
        ],
        what_model_looks_for=(
            "moderate oval axis ratio, smooth concentric isophotes, and absence "
            "of crisp disk or spiral substructure"
        ),
        astrophysical_notes=(
            "Their apparent elongation depends both on intrinsic 3D shape and "
            "viewing angle relative to Earth."
        ),
        common_confusions=(
            "The boundary between Round Smooth (E0–E2), In-between Smooth (E3–E5), "
            "and Cigar-shaped Smooth (E6–E7) is subjective even for human volunteers."
        ),
    ),
    4: GalaxyClassInfo(
        id=4,
        name="Cigar Shaped Smooth Galaxies",
        short_name="Cigar Smooth",
        hubble_type="E6 – E7 / S0",
        color_hex="#d35400",
        description=(
            "Strongly elongated, smooth galaxies without obvious dust lanes, "
            "either highly flattened ellipticals or featureless lenticulars."
        ),
        key_features=[
            "High axis ratio (narrow, elongated spindle shape)",
            "Smooth, featureless brightness distribution",
            "Warm red-yellow coloration with little clumpy blue emission",
        ],
        what_model_looks_for=(
            "narrow elongated envelope, smooth axial light profile, and absence "
            "of a dark equatorial dust lane or central bulge protrusion"
        ),
        astrophysical_notes=(
            "Because this is the smallest class in Galaxy10 DECaLS (~334 samples), "
            "models have far fewer training examples than for smooth round or disk classes."
        ),
        common_confusions=(
            "Often confused with Edge-on Galaxies without Bulge (class 8) or "
            "In-between Smooth Galaxies (class 3)."
        ),
    ),
    5: GalaxyClassInfo(
        id=5,
        name="Barred Spiral Galaxies",
        short_name="Barred Spiral",
        hubble_type="SBa – SBc",
        color_hex="#3498db",
        description=(
            "Face-on or moderately inclined spiral galaxies featuring a bright, "
            "straight central bar of stars spanning the nucleus from which spiral arms emerge."
        ),
        key_features=[
            "Linear central bar crossing the galactic bulge",
            "Spiral arms launching from opposite ends of the bar",
            "Blue star-forming knots along the arms around a yellower core",
        ],
        what_model_looks_for=(
            "high-contrast linear bar structure through the central bulge and "
            "the elbow/junction where curved arms attach to the bar ends"
        ),
        astrophysical_notes=(
            "Stellar bars funnel gas toward the center of a galaxy, fueling "
            "nuclear starbursts and possibly feeding central supermassive black holes."
        ),
        common_confusions=(
            "Commonly confused with Unbarred Tight or Loose Spiral Galaxies when "
            "the bar is weak, foreshortened by inclination, or unresolved."
        ),
    ),
    6: GalaxyClassInfo(
        id=6,
        name="Unbarred Tight Spiral Galaxies",
        short_name="Tight Spiral",
        hubble_type="Sa – Sb",
        color_hex="#2980b9",
        description=(
            "Spiral galaxies without a prominent central bar whose arms are "
            "wound tightly around a relatively bright, dominant central bulge."
        ),
        key_features=[
            "Tightly wound, closely spaced spiral arms",
            "Prominent smooth central bulge",
            "No distinct straight bar across the center",
        ],
        what_model_looks_for=(
            "tightly coiled concentric/spiral arcs around a luminous bulge and "
            "low spacing between successive arm windings"
        ),
        astrophysical_notes=(
            "Tight spirals typically have a higher bulge-to-disk ratio and "
            "somewhat older inner stellar populations than loose spirals."
        ),
        common_confusions=(
            "Frequently confused with Unbarred Loose Spiral Galaxies (class 7) "
            "and Barred Spiral Galaxies (class 5)."
        ),
    ),
    7: GalaxyClassInfo(
        id=7,
        name="Unbarred Loose Spiral Galaxies",
        short_name="Loose Spiral",
        hubble_type="Sc – Sd",
        color_hex="#1abc9c",
        description=(
            "Spiral galaxies lacking a strong bar whose arms are open, loosely "
            "wound, and often dotted with bright blue clumps of young stars."
        ),
        key_features=[
            "Wide, open, loosely wound spiral arms",
            "Relatively small or faint central bulge",
            "Clumpy blue star-forming knots and pink/blue patches",
        ],
        what_model_looks_for=(
            "open sweeping outer arm arcs, wide dark inter-arm gaps, and "
            "clumpy high-contrast texture across the outer disk"
        ),
        astrophysical_notes=(
            "Loose spirals are typically gas-rich and actively forming stars "
            "throughout their extended disks."
        ),
        common_confusions=(
            "Most commonly confused with Unbarred Tight Spiral Galaxies (class 6) "
            "or Disturbed Galaxies (class 0) when arms look asymmetric."
        ),
    ),
    8: GalaxyClassInfo(
        id=8,
        name="Edge-on Galaxies without Bulge",
        short_name="Edge-on (No Bulge)",
        hubble_type="Sd / Sc (edge-on)",
        color_hex="#9b59b6",
        description=(
            "Flat disk galaxies viewed nearly edge-on with little to no swollen "
            "central bulge protruding above or below the plane of the disk."
        ),
        key_features=[
            "Very thin, flat linear disk silhouette",
            "Uniform thickness across the center (minimal bulge)",
            "Occasional faint dust lane along the midplane",
        ],
        what_model_looks_for=(
            "thin elongated disk alignment with a flat, uniform central width "
            "rather than a rounded bulge perpendicular to the disk plane"
        ),
        astrophysical_notes=(
            "Thin, bulgeless edge-on disks help astronomers study disk vertical "
            "structure and interstellar dust extinction directly."
        ),
        common_confusions=(
            "Often confused with Cigar Shaped Smooth Galaxies (class 4) or "
            "Edge-on Galaxies with Bulge (class 9)."
        ),
    ),
    9: GalaxyClassInfo(
        id=9,
        name="Edge-on Galaxies with Bulge",
        short_name="Edge-on (Bulge)",
        hubble_type="S0 – Sb (edge-on)",
        color_hex="#8e44ad",
        description=(
            "Disk galaxies seen nearly edge-on exhibiting a distinct rounded or "
            "boxy central bulge rising visibly above the thin disk plane."
        ),
        key_features=[
            "Elongated thin disk extending from both sides",
            "Clear rounded/bright central bulge perpendicular to the disk",
            "Often displays a dark equatorial dust lane bisecting the bulge",
        ],
        what_model_looks_for=(
            "the bright swollen central bulge protruding perpendicular to the "
            "flat outer disk, plus any high-contrast dust lane across the core"
        ),
        astrophysical_notes=(
            "Viewing a spiral galaxy edge-on reveals the 3D distinction between "
            "its thin star-forming disk and older, spheroidal central bulge."
        ),
        common_confusions=(
            "Sometimes confused with Edge-on Galaxies without Bulge (class 8) "
            "when the bulge is compact or viewed at a slight tilt."
        ),
    ),
}

CLASS_NAMES: List[str] = [GALAXY_CLASSES[i].name for i in range(10)]
SHORT_CLASS_NAMES: List[str] = [GALAXY_CLASSES[i].short_name for i in range(10)]
NUM_CLASSES = 10

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
