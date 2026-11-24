# fish_info.py
# Species details shown in the app. This is a lookup table, NOT a model output.

INTRO = "Introduced / Invasive (see source)"
NV = "Not verified"


def entry(sci, common, habitat, size, diet, status, notes=""):
    return {"scientific_name": sci, "common_names": common, "habitat": habitat,
            "size": size, "diet": diet, "status": status, "notes": notes}


FISH_INFO = {
    "Bangus": entry("Chanos chanos", "Milkfish, bangus", "Coastal waters, brackish and freshwater ponds",
                    "Up to about 1 m", "Algae and small bottom organisms", "Native", "Widely farmed in the Philippines."),
    "Big Head Carp": entry("Hypophthalmichthys nobilis", "Bighead carp", "Lakes and slow rivers",
                           "Up to about 1.4 m", "Zooplankton (filter feeder)", INTRO, "Native to China; aquaculture species."),
    "Black Spotted Barb": entry(NV + " (possibly Puntius binotatus)", "Spotted barb", "Streams, rivers, lakes",
                                "Small (under 20 cm)", NV, "Native", "Check the exact species of this folder."),
    "Catfish": entry(NV + " (folder may mix species)", "Catfish", "Ponds, rivers, lakes",
                     NV, "Omnivore / scavenger", NV, "Dataset folder may contain more than one species."),
    "Climbing Perch": entry("Anabas testudineus", "Climbing perch", "Ponds, swamps, slow waters",
                            "Up to about 25 cm", "Omnivore", "Native", "Can breathe air and survive out of water for a while."),
    "Fourfinger Threadfin": entry("Eleutheronema tetradactylum", "Fourfinger threadfin", "Coastal, estuaries, river mouths",
                                  "Up to about 2 m", "Fish and crustaceans", "Native", "Mainly brackish / marine."),
    "Freshwater Eel": entry("Anguilla spp.", "Freshwater eel, igat", "Rivers and lakes; breeds at sea",
                            "Up to over 1 m", "Fish, crustaceans, insects", "Native", "Species not verified for this folder."),
    "Glass Perchlet": entry("Ambassis spp.", "Glassfish, glass perchlet", "Estuaries, rivers, lakes",
                            "Small (under 15 cm)", "Small crustaceans and insects", "Native", "Species not verified for this folder."),
    "Goby": entry("Family Gobiidae (species not verified)", "Goby", "Brackish and freshwater, bottom dwelling",
                  "Small", "Small invertebrates", "Native", "Many look-alike species."),
    "Gold Fish": entry("Carassius auratus", "Goldfish", "Ponds and slow rivers",
                       "Up to about 30 cm in the wild (verify)", "Omnivore", INTRO, "Native to East Asia; released from the aquarium trade."),
    "Gourami": entry("Family Osphronemidae (species not verified)", "Gourami", "Ponds, swamps, slow waters",
                     NV, "Omnivore", INTRO, "Check which gourami species is in the dataset."),
    "Grass Carp": entry("Ctenopharyngodon idella", "Grass carp", "Lakes and rivers",
                        "Up to about 1.5 m", "Aquatic plants", INTRO, "Native to China; can reduce aquatic vegetation."),
    "Green Spotted Puffer": entry("Dichotomyctere nigroviridis", "Green spotted puffer", "Brackish estuaries and mangroves",
                                  "Up to about 17 cm", "Snails, crustaceans", "Native", "Puffers can be toxic; do not eat."),
    "Indian Carp": entry(NV + " (e.g. Labeo rohita, Catla catla)", "Indian major carp, rohu", "Rivers, ponds",
                         NV, "Omnivore / plankton", INTRO, "Native to South Asia."),
    "Indo-Pacific Tarpon": entry("Megalops cyprinoides", "Indo-Pacific tarpon, ox-eye herring", "Estuaries, lagoons, rivers",
                                 "Up to about 1.5 m", "Fish and crustaceans", "Native", "Euryhaline (tolerates fresh and salt water)."),
    "Jaguar Gapote": entry("Parachromis managuensis", "Jaguar guapote", "Lakes and rivers",
                           "Up to about 55 cm (verify)", "Fish (predator)", INTRO, "Native to Central America."),
    "Janitor Fish": entry("Pterygoplichthys spp.", "Janitor fish, suckermouth catfish", "Rivers, lakes, canals",
                          "Up to about 50 cm (verify)", "Algae and detritus", INTRO, "Native to South America; burrows in banks."),
    "Knifefish": entry(NV + " (possibly Chitala ornata)", "Knifefish, featherback", "Slow rivers, ponds",
                       NV, "Fish and invertebrates", INTRO, "Check the exact species."),
    "Long-Snouted Pipefish": entry(NV + " (Family Syngnathidae)", "Pipefish", "Estuaries, rivers, vegetation",
                                   "Small", "Tiny crustaceans", "Native", "Check the exact species."),
    "Mosquito Fish": entry("Gambusia affinis", "Mosquitofish", "Ponds, ditches, slow waters",
                           "Up to about 7 cm", "Insects and larvae", INTRO, "Native to North America; spread for mosquito control."),
    "Mudfish": entry(NV, "Mudfish", "Muddy ponds and swamps",
                     NV, "Carnivore", "Native", "Common name is ambiguous; check the folder."),
    "Mullet": entry("Family Mugilidae (e.g. Mugil cephalus)", "Mullet", "Coastal, estuaries, lower rivers",
                    "Up to about 1 m", "Detritus and algae", "Native", "Species not verified for this folder."),
    "Pangasius": entry("Pangasianodon hypophthalmus", "Striped catfish, pangasius", "Large rivers, ponds",
                       "Up to about 1.3 m", "Omnivore", INTRO, "Native to the Mekong basin; aquaculture species."),
    "Perch": entry(NV, "Perch", "Rivers, lakes, estuaries",
                   NV, "Carnivore", NV, "Common name is ambiguous; check the folder."),
    "Scat Fish": entry("Scatophagus argus", "Spotted scat", "Estuaries, mangroves, lower rivers",
                       "Up to about 38 cm", "Omnivore", "Native", "Fins have venomous spines."),
    "Silver Barb": entry("Barbonymus gonionotus", "Silver barb, Java barb", "Rivers, ponds, floodplains",
                         "Up to about 35 cm", "Mostly plants, some invertebrates", INTRO, "Native to mainland Southeast Asia and Java."),
    "Silver Carp": entry("Hypophthalmichthys molitrix", "Silver carp", "Rivers and lakes",
                         "Up to about 1 m", "Phytoplankton (filter feeder)", INTRO, "Native to China; aquaculture species."),
    "Silver Perch": entry(NV, "Silver perch", NV,
                          NV, NV, "Native", "Common name is ambiguous; check the folder."),
    "Snakehead": entry("Channa striata (folder may mix species)", "Snakehead, dalag", "Ponds, swamps, rivers",
                       "Up to about 1 m", "Fish and frogs (predator)", "Native", "Can breathe air."),
    "Tenpounder": entry("Elops spp. (e.g. Elops machnata)", "Tenpounder, ladyfish", "Coastal, estuaries, lower rivers",
                        "Up to about 1 m", "Fish and crustaceans", "Native", "Often confused with Indo-Pacific Tarpon."),
    "Tilapia": entry("Oreochromis spp. (e.g. O. niloticus)", "Tilapia", "Lakes, rivers, ponds",
                     "Up to about 60 cm", "Omnivore", INTRO, "Native to Africa; widely farmed."),
}

SOURCES = [
    "FishBase (fishbase.org)",
    "NAST Philippines, assessment of introduced freshwater fishes (cite the exact document)",
]

DEFAULT = entry("No info available", "-", "-", "-", "-", "-", "")


def get_info(species):
    return FISH_INFO.get(species, DEFAULT)


if __name__ == "__main__":
    import json
    names = json.load(open("models/class_names.json"))
    missing = [n for n in names if n not in FISH_INFO]
    assert not missing, f"Missing from FISH_INFO: {missing}"
    import config
    inv_missing = [s for s in config.INVASIVE_SPECIES if s not in names]
    assert not inv_missing, f"Invasive species not in class_names.json: {inv_missing}"
    print("OK:", len(FISH_INFO), "species")
