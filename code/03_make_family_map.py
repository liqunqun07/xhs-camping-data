# -*- coding: utf-8 -*-
"""Step 3: Topic naming and experience family mapping."""
import _tf_guard
import pandas as pd
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "output", "results")
MODELS = os.path.join(ROOT, "output", "models")
os.makedirs(RES, exist_ok=True)

# topic: (name_en, family_code, family_en, naming_evidence_summary)
NAMES = {
    0: ("Family farm parks", "F2", "Family farms & team-building", "Animal, farm, fruit picking, and slide keywords align with family farm outings"),
    1: ("Overseas luxury camping", "F1", "Aesthetic & luxury experiences", "Malaysia and New Zealand luxury camping tents with full service amenities"),
    2: ("Farmstead team-building", "F2", "Family farms & team-building", "Company team-building, fruit picking, and fishing at farmsteads"),
    3: ("Aesthetic gear & records", "F1", "Aesthetic & luxury experiences", "Aesthetic gear, lifestyle awards, and luxury camping journal notes"),
    4: ("Hiking & trekking routes", "F3", "Hiking & outdoor sports", "Trail ascent, circular trails, elevation, and trekking route guides"),
    5: ("City-fringe hidden gems", "F4", "Urban parks & city-fringe leisure", "Nearby urban escapes and niche destination recommendation lists"),
    6: ("Hangzhou campsites", "F4", "Urban parks & city-fringe leisure", "Hangzhou, Fuyang, campsites, and site inspection guides"),
    7: ("Urban park cycling", "F4", "Urban parks & city-fringe leisure", "Dongguan Songshan Lake cycling and lakeside cycling guides"),
    8: ("Sunrise & cloud-sea viewing", "F3", "Hiking & outdoor sports", "Sunrise, dawn, cloud sea, and mountain peak viewing guides"),
    9: ("New Year bonfire events", "F6", "Festivals, markets & creative events", "New Year countdown, fireworks, and bonfire events"),
    10: ("Coastal city trips", "F7", "Coastal & hot-spring resorts", "Qingdao, beaches, tidal flats, and coastal travel guides"),
    11: ("Hot springs & water parks", "F7", "Coastal & hot-spring resorts", "Hot springs, water parks, swimsuits, and bathhouse reviews"),
    12: ("Shanghai campsite services", "F1", "Aesthetic & luxury experiences", "Shanghai campsite packages, proposals, and campsite event services"),
    13: ("Ancient villages & secret spots", "F5", "Rural idyll & nature viewing", "Ningbo ancient villages, trails, streams, and village guides"),
    14: ("Industrial art parks", "F6", "Festivals, markets & creative events", "Industrial factory spaces, graffiti, exhibitions, and art park markets"),
    15: ("Autumn foliage guides", "F5", "Rural idyll & nature viewing", "Ginkgo, metasequoia, autumn colors, and fall foliage guides"),
    16: ("Rural villages & rice fields", "F5", "Rural idyll & nature viewing", "Paddy fields, ancient villages, and rural countryside scenery"),
    17: ("HK/TW luxury camping", "F1", "Aesthetic & luxury experiences", "Hong Kong and Taiwan luxury camping and lazy camping resorts"),
    18: ("Hot-spring courtyard stays", "F7", "Coastal & hot-spring resorts", "Private hot springs, courtyards, room types, and hot-spring inn reviews"),
    19: ("Botanical gardens & blooms", "F5", "Rural idyll & nature viewing", "Botanical gardens, cherry blossoms, and flower blooming guides"),
    20: ("Riverside & lakeside spots", "F4", "Urban parks & city-fringe leisure", "River embankments, lakeside, and free outdoor waterside spots"),
    21: ("Guangdong luxury campsites", "F1", "Aesthetic & luxury experiences", "Wet/dry separation, luxury camping hot-spring tents in Guangdong"),
    22: ("Grassland & highland meadows", "F5", "Rural idyll & nature viewing", "Grasslands, alpine meadows, and scenic pastureland spots"),
    23: ("Chengdu & west-Sichuan fringe", "F4", "Urban parks & city-fringe leisure", "Dujiangyan, Mount Qingcheng, and Chengdu-fringe travel guides"),
    24: ("Team-building camping", "F2", "Family farms & team-building", "Corporate team building, dinners, and group camping events"),
    25: ("Chengdu urban parks & citywalk", "F4", "Urban parks & city-fringe leisure", "Metro, urban parks, wetlands, and citywalk checklist posts"),
    26: ("Space-cabin nature healing", "F1", "Aesthetic & luxury experiences", "Space cabins, nature healing, and modular cabin stays"),
    27: ("Chongqing city-fringe trips", "F4", "Urban parks & city-fringe leisure", "Nanchuan, Beibin, riverbanks, and Chongqing-fringe day trips"),
    28: ("Urban markets & festivals", "F6", "Festivals, markets & creative events", "Creative markets, public plazas, bread festivals, and pop-up events"),
    29: ("Pet-friendly outings", "F8", "Gear & lifestyle culture", "Dogs, pet-friendly venues, and outings with pets"),
    30: ("Urban scenic landmarks", "F4", "Urban parks & city-fringe leisure", "Yuelu Mountain, Orange Isle, Mount Lu, and famous landmarks"),
    31: ("Shenzhen parks & coast", "F4", "Urban parks & city-fringe leisure", "Shenzhen Bay, Dapeng Peninsula, metro access, and child outings"),
    32: ("Outdoor clubs & buddy groups", "F3", "Hiking & outdoor sports", "Group leaders, outdoor clubs, and buddy trekking networks"),
    33: ("Wild-luxury stays", "F1", "Aesthetic & luxury experiences", "Wild luxury, high-end tented suites, and scenic luxury camping hotels"),
    34: ("Camping gear guides", "F8", "Gear & lifestyle culture", "Gear storage, sleeping bags, roll tables, and novice gear guides"),
    35: ("Australian vineyard stays", "F1", "Aesthetic & luxury experiences", "Melbourne, wineries, kangaroos, and Australian luxury camping experiences"),
}

rows = []
for t, (en, fc, fene, note) in NAMES.items():
    rows.append({"topic": t, "name_en": en, "family": fc, "family_en": fene, "naming_note": note})
nm = pd.DataFrame(rows).sort_values("topic")
nm.to_csv(f"{RES}/topic_names.csv", index=False)
nm[["topic", "family", "family_en"]].to_csv(f"{RES}/family_map.csv", index=False)
print(nm.groupby(["family", "family_en"]).size())
print("Saved topic_names.csv and family_map.csv. DONE")
