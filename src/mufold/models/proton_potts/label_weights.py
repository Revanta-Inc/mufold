REVISION = "09682abfa7d20e0abcdeea0490b7a4b1c190aee3"
FILENAME = "proton_labeler_v6.safetensors"
SOURCE_DIR = "vendor/ProtonPottsMPNN/foundry/models/mpnn/src/mpnn/transforms/ev6/weights"

# Verify SHA-256 before unpickling.
SHA256 = {
    "acid/fold1.pkl": "66872bea6b8e36c64e2358a59adba936be918e22920628513450c532d5e84d83",
    "acid/fold2.pkl": "25430e7df829427cb84450da0279df61d054a099fccbae0ede9579703e41f179",
    "acid/fold3.pkl": "34a70ea3e4b39f0521a0b034eb4f48d533ac06d7575841e284853bdda4dcf034",
    "acid/fold4.pkl": "73e65538f9c0fb865201bbf7f864ca3394baff2d1c114db2f28fba974a21120e",
    "acid/fold5.pkl": "9d81f46b009eb5d08d706fb859be814eeb7526ca0f5a1d08cdf344991624469e",
    "his/fold1.pkl": "ce4073cefb0f2afc3f357dc773dd634763307276d3628593b8ce2969b19d8ce0",
    "his/fold2.pkl": "21903320b96e14db8a71b94e4bd3eaacc1c09de557b4af28e23c015e027193e1",
    "his/fold3.pkl": "2c013f9cb216782cebdc153db213936afd78e89e4a2e754a745c39ae448c87f8",
    "his/fold4.pkl": "ca8a8ae5b7c2ebd8bdab054f7b51ce9c3540d71e93be77f024b7b8aef67a0ee1",
    "his/fold5.pkl": "32a4ad5a71cec9ac90ed9e3ecf4989f2304645d13e7e26cc9f397b5478659587",
}
KINDS = ("his", "acid")
N_FOLDS = 5
# Each pair contains a standard-deviation cutoff and a probability threshold. The latter uses the his0.3_acid0.06
# training setting.
OPERATING_POINTS = {"his": (0.20, 0.30), "acid": (0.30, 0.06)}

# Categories pinned at training time (sorted, ``__NAN__`` last). The FLAML pickles carry no category
# list, so a predict-time batch would otherwise derive codes from whichever classes it happens to contain.
SEQ = ("acidic", "aliphatic", "aromatic", "basic", "glypro", "his", "none", "polar", "__NAN__")
CATEGORIES = {"sse": ("a", "b", "c", "__NAN__"), **dict.fromkeys(("seq-2", "seq-1", "seq+1", "seq+2"), SEQ)}
