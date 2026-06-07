# TAAC2026 Dataset Column Dictionary (inferred)

> This document, based on the statistics of the `data_sample_1000` subset (see `analysis_output/`) and the official schema description, performs **morphological analysis and semantic guessing** of the 120 columns.
> Since the data is fully anonymized, the exact business meaning of columns cannot be determined with 100% certainty, but value ranges, alignment relationships, and distribution characteristics provide strong hints for feature engineering.

## Revision History

- **v2**: Using the exact std value of `dense_89/90/91` (=1/√10) and the neat percentages of `int_89/90/91`, **corrected** the previous wrong guess of "Top-10 recall + similarity". New conclusion: the dense part is a dim=10 L2-normalized user embedding, and the int part is a constant template shared by all users. See the 🆕 marks in Sections 3 and 4.
- **v1**: Initial draft, giving a first round of guesses based on unique count / length / value range / null rate.

---

## 1. ID & Label (5 columns)

| Column | dtype | unique | value range | null% | Inferred semantics | Basis |
|---|---|---|---|---|---|---|
| `user_id` | int64 | 1000 | 2.7M ~ 12.7M | 0% | Unique user ID | 1000 unique = one user per row |
| `item_id` | int64 | 837 | 6854 ~ 2.78e8 | 0% | Ad/item ID | Same magnitude as `domain_c_seq_47` |
| `label_type` | int32 | 2 | {1, 2} | 0% | Label type (impression/click or click/conversion) | mean 1.12, mostly 1 |
| `label_time` | int64 | 553 | 1.7727e9 range | 0% | Label generation time (Unix seconds) | ≥ `timestamp` |
| `timestamp` | int64 | 501 | 1.7727e9 range | 0% | Sample/request/impression time | Slightly earlier than `label_time` |

---

## 2. User Int Scalar (35 columns) — User basic attributes / profile tags

| Column | unique | range | null% | Inferred semantics |
|---|---|---|---|---|
| `user_int_feats_1` | 3 | 1-4 | 0% | **Gender** (incl. unknown) |
| `user_int_feats_3` | 341 | 9-1839 | 3% | **Province/city/geo-grid ID** (medium granularity) |
| `user_int_feats_4` | 268 | 1-986 | 3% | Resident district / POI grid |
| `user_int_feats_48` | 52 | 3-99 | 0.2% | **Age** (natural age range) |
| `user_int_feats_49` | 2 | 1-2 | 0.7% | Binary attribute (married / registered) |
| `user_int_feats_50` | 2 | 0-1 | 0.4% | Binary switch (member / paid) |
| `user_int_feats_51` | 5 | 40-150 | 0.1% | Education / income tier |
| `user_int_feats_52` | 36 | 5-174 | 0.1% | Occupation / industry |
| `user_int_feats_53` | 264 | 3-557 | 0.1% | Interest major category ID |
| `user_int_feats_54` | 462 | 3-2843 | 36.8% | Interest mid category (low coverage) |
| `user_int_feats_55` | 13 | 8-41 | 1.9% | Device/OS major category (model bucket) |
| `user_int_feats_56` | 405 | 1-1434 | 1.9% | Device model subdivision ID |
| `user_int_feats_57` | 105 | 2-250 | 3.1% | App version / client type |
| `user_int_feats_58` | 2 | 1-2 | 15% | Device network type (WiFi/4G) |
| `user_int_feats_59` | 8 | 1-14 | 15% | Network carrier / connection status |
| `user_int_feats_82` | 23 | 1-23 | 20% | **Active time-slot bucket** or **province** (23 ≈ number of China's provincial regions) |
| `user_int_feats_86` | 61 | 2-245 | 69% | Sparser commercial attribute (spending tier / payment layer) |
| `user_int_feats_92` | 2 | 1-2 | 49% | Sparse profile tag (audience/interest token) |
| `user_int_feats_93` | 36 | 1-37 | 17% | Sparse profile tag (medium granularity) |
| `user_int_feats_94` | 6 | 1-6 | 52% | Sparse profile tag (small vocab) |
| `user_int_feats_95` | 3 | 1-3 | 32% | Sparse profile tag (high/mid/low) |
| `user_int_feats_96` | 3 | 1-3 | 68% | Sparse profile tag |
| `user_int_feats_97` | 3 | 1-3 | 29% | Sparse profile tag |
| `user_int_feats_98` | 3 | 1-3 | 10% | Sparse profile tag |
| `user_int_feats_99` | 2 | 1-3 | 81% | Sparse profile tag (extremely sparse) |
| `user_int_feats_100` | 2 | 1-2 | 85% | Sparse profile tag |
| `user_int_feats_101` | 2 | 2-3 | 91% | Sparse profile tag (extremely sparse) |
| `user_int_feats_102` | 2 | 1-3 | 88% | Sparse profile tag |
| `user_int_feats_103` | 3 | 1-3 | 86% | Sparse profile tag |
| `user_int_feats_104` | 3 | 1-3 | 37% | Sparse profile tag |
| `user_int_feats_105` | 3 | 1-3 | 31% | Sparse profile tag |
| `user_int_feats_106` | 3 | 1-3 | 16% | Sparse profile tag |
| `user_int_feats_107` | 2 | 1-2 | 30% | Sparse profile tag |
| `user_int_feats_108` | 6 | 2-7 | 52% | Sparse profile tag |
| `user_int_feats_109` | 7 | 1-7 | 85% | Sparse profile tag |

> **`user_int_feats_92-109`**, these 18 columns share a common trait: **low cardinality (2-7) + high null (10%-91%) + values mostly in {1,2,3}**, a typical audience-profile token of "whether a tag is owned + tag level". Recommend embedding + masking.

---

## 3. User Int Array (11 columns) — Multi-value user features

| Column | length (max) | value range | unique | null% | Inferred semantics |
|---|---|---|---|---|---|
| `user_int_feats_15` | 1-13 (mean 3.75) | 5-1171 | 447 | 14% | **Set of followed interest tags** |
| `user_int_feats_60` | 1-2 | only {2} | 1 | 59% | Flag bit (behavior-presence flag) |
| `user_int_feats_62` | 1-5 (mean 2.27) | 2-10 | 7 | 7% | **L1 interest category** (aligned with dense_62) |
| `user_int_feats_63` | 1-11 (mean 2.75) | 0-45 | 33 | 7% | **L2 interest category** (aligned with dense_63) |
| `user_int_feats_64` | 1-18 (mean 4.11) | 1-50 | 45 | 7% | **L3 interest category** (aligned with dense_64) |
| `user_int_feats_65` | 1-49 (mean 6.21) | 1-442 | 218 | 8% | **L4 interest category** (aligned with dense_65) |
| `user_int_feats_66` | 1-66 (mean 7.81) | 1-1472 | 533 | 9% | **L5 interest leaf category** (aligned with dense_66) |
| `user_int_feats_80` | 1-5 (mean 1.45) | 1-12 | 12 | 20% | User identity/account feature (set of subscribed services) |
| `user_int_feats_89` | **fixed 10** | 0-9 | 5 | 5.5% | **🆕 Constant template (same multiset per row)**: a "dimension→entity" schema label for dense_89 |
| `user_int_feats_90` | **fixed 10** | 0-9 | 6 | 9% | **🆕 Constant template**: dimension schema of dense_90 |
| `user_int_feats_91` | **fixed 10** | 0-9 | 7 | 45% | **🆕 Constant template**: dimension schema of dense_91 |

> 🚩 **Important correction**: these three columns are **not recall candidate IDs**. The frequency distribution shows each value's share is a neat 10%/20%/30%, and each row is the same fixed template (e.g. 89 contains exactly a multiset like `[0,2,2,2,3,3,8,8,9,9]` per row), with no difference between users. They **can be dropped directly** in the model — they are just the "dimension naming" of the dense part.

---

## 4. User Dense Features (10 columns)

| Column | form | value range | null% | Inferred semantics |
|---|---|---|---|---|
| `user_dense_feats_61` | fixed dim=**256** | -0.25 ~ 0.20 | 0.2% | Given by the problem: **SUM**-pooled user embedding |
| `user_dense_feats_87` | fixed dim=**320** | -0.68 ~ 0.68 | 1.5% | Given by the problem: **LMF4Ads** user embedding |
| `user_dense_feats_62` | aligned with int_62 | 32 ~ 4.95M | 7% | **Cumulative behavior stats under L1 category** (impression/click/dwell time) |
| `user_dense_feats_63` | aligned with int_63 | 6 ~ 4.86M | 7% | Cumulative behavior stats under L2 category |
| `user_dense_feats_64` | aligned with int_64 | 23 ~ 12.76M | 7% | Cumulative behavior stats under L3 category |
| `user_dense_feats_65` | aligned with int_65 | 5 ~ 18.4M | 8% | Cumulative behavior stats under L4 category |
| `user_dense_feats_66` | aligned with int_66 | 5 ~ 18.4M | 9% | Cumulative behavior stats under L5 category |
| `user_dense_feats_89` | fixed dim=10 | -0.72 ~ 0.91, mean=0, **std=0.3162** | 5.5% | **🆕 dim=10 L2-normalized user embedding** (‖x‖₂=1 per row) |
| `user_dense_feats_90` | fixed dim=10 | -0.72 ~ 0.88, mean=0, **std=0.3162** | 9% | **🆕 dim=10 L2-normalized user embedding** |
| `user_dense_feats_91` | fixed dim=10 | -0.78 ~ 0.91, mean=0, **std=0.3162** | 45% | **🆕 dim=10 L2-normalized user embedding** (lowest coverage) |

> 🚩 **Important correction**: the std of `dense_89/90/91` is strictly equal to `1/√10 ≈ 0.3162`, indicating each row vector is L2-normalized (`Σxᵢ² = 1`). They are **3 small dim=10 user embeddings** (possibly from 3 different anchor systems / time windows / model snapshots), **not recall scores**. When modeling, just concat them as dim=10 dense vectors; no attention needed.
>
> ✅ All 8 int/dense length-alignment checks passed (see `aligned_pairs_check.csv`).
> ⚠️ **dense_62-66 span 6 orders of magnitude**; **log1p or quantile normalization is mandatory** before feeding the model.

---

## 5. Item Int Scalar (13 columns)

| Column | unique | range | null% | Inferred semantics |
|---|---|---|---|---|
| `item_int_feats_5` | 82 | 4-325 | 0.2% | Ad slot / placement |
| `item_int_feats_6` | 216 | 0-977 | 0.2% | **Industry major category** (level-1 industry) |
| `item_int_feats_7` | 349 | 0-2806 | 0.2% | **Industry level-2** |
| `item_int_feats_8` | 226 | -1 ~ 2431 | 0.2% | Industry level-3 (**-1 = missing sentinel**) |
| `item_int_feats_9` | 24 | 3-37 | 0.2% | Promotion goal / bidding method |
| `item_int_feats_10` | 110 | 2-309 | 0.2% | Creative type / landing-page type |
| `item_int_feats_12` | 352 | 0-2777 | 0.2% | Industry subcategory |
| `item_int_feats_13` | 8 | 1-8 | 0.2% | **Material type** (image-text/video/card/native...) |
| `item_int_feats_16` | 662 | 2-35259 | 0.2% | **Advertiser / advertiser_id** |
| `item_int_feats_81` | 3 | 0-2 | 0.2% | Billing method (CPM/CPC/oCPX) |
| `item_int_feats_83` | 22 | 1-31 | 83% | Creative detail (filled only for some ads) |
| `item_int_feats_84` | 66 | 3-226 | 83% | Creative detail (landing-page/component ID) |
| `item_int_feats_85` | 103 | 4-1001 | 83% | Creative detail |

## 6. Item Int Array (1 column)

| Column | length (max) | value range | unique | null% | Inferred semantics |
|---|---|---|---|---|---|
| `item_int_feats_11` | 1-20 (mean 3.72) | 38-32505 | 924 | 44% | **Item multi-tag** (problem statement's "multi-label information") |

---

## 7. Domain Sequence Features (45 columns) — behavior sequences of 4 domains

Within each domain, multiple columns are **same-row, same-length**, forming a "flat-stored multi-field sequence".

### Overall characteristics

| Domain | columns | avg length | max length | null% | Notes |
|---|---|---|---|---|---|
| A | 9 | 705 | 1888 | 0.5% | Medium length |
| B | 14 | 578 | 1952 | 1.2% | Richest fields |
| C | 12 | 450 | 3894 | 0.2% | **Shares ID space with the target item** |
| D | 10 | 1196 | 3951 | 8% | Longest sequence |

### Domain A (9 columns) — inferred "ad/impression behavior domain"

| Column | role | value characteristics |
|---|---|---|
| `domain_a_seq_38` | item_id | -1 ~ 1.2M |
| `domain_a_seq_39` | **timestamp** | 1.77e9 |
| `domain_a_seq_40` | action_type | 17 unique, 0-18 |
| `domain_a_seq_41` | sub-action / scene | 9 unique, 2-11 |
| `domain_a_seq_42` | category L1 | 0-1017, 407 unique |
| `domain_a_seq_43` | category L2 | 0-3449, 1263 unique |
| `domain_a_seq_44` | category L3 / advertiser | 0-15146, 3002 unique |
| `domain_a_seq_45` | category L4 | 0-9212, 2389 unique |
| `domain_a_seq_46` | creative/material type | 0-17, 12 unique |

### Domain B (14 columns) — inferred "content/video domain" (item_id magnitude ~140M)

| Column | role | value characteristics |
|---|---|---|
| `domain_b_seq_67` | **timestamp** | 1.77e9 |
| `domain_b_seq_68` | action_type 1 | 23 unique, 0-27 |
| `domain_b_seq_69` | item_id | 0 ~ 1.4e8 |
| `domain_b_seq_70` | category L1 | 0-733 |
| `domain_b_seq_71` | category L2 | 0-2690 |
| `domain_b_seq_72` | category L3 | 0-10489 |
| `domain_b_seq_73` | category L4 | 0-7238 |
| `domain_b_seq_74` | author/creator ID (incl. -1) | -1 ~ 638923 |
| `domain_b_seq_75` | action_type 2 | 20 unique, 0-29 |
| `domain_b_seq_76` | tag ID (incl. -1) | -1 ~ 164031 |
| `domain_b_seq_77` | device/placement | 127 unique, 0-167 |
| `domain_b_seq_78` | mid-granularity category | 0-4319 |
| `domain_b_seq_79` | mid-granularity category | 0-11780 |
| `domain_b_seq_88` | large-vocab tag (incl. -1) | -1 ~ 288958 |

### Domain C (12 columns) — **same item_id space as the target domain**

| Column | role | value characteristics |
|---|---|---|
| `domain_c_seq_27` | **timestamp** | 1.77e9 |
| `domain_c_seq_28` | action_type | 59 unique, 2-74 |
| `domain_c_seq_29` | advertiser ID | 0 ~ 8.2M |
| `domain_c_seq_30` | category L1 | 0-857 |
| `domain_c_seq_31` | fine category (incl. -1) | -1 ~ 7085 |
| `domain_c_seq_32` | sub-action 1 | 6 unique, 1-6 |
| `domain_c_seq_33` | sub-action 2 | 3 unique, 1-3 |
| `domain_c_seq_34` | large-vocab category/tag | 8 ~ 1.99M |
| `domain_c_seq_35` | category L2 | 0-3003 |
| `domain_c_seq_36` | large-vocab category | 0 ~ 1.51M |
| `domain_c_seq_37` | fine category (incl. -1) | -1 ~ 9974 |
| `domain_c_seq_47` | **item_id** (same space as the main item_id) | 0 ~ 2.79e8 |

> 🔑 **Domain C is the modeling focus**: it shares the ID space with the target item, so it can be directly used for target attention (DIN/SIM/ETA, etc.).

### Domain D (10 columns) — inferred "organic content browsing domain" (longest sequence)

| Column | role | value characteristics |
|---|---|---|
| `domain_d_seq_17` | action_type | 4 unique, 1-4 |
| `domain_d_seq_18` | category L1 | 0-974 |
| `domain_d_seq_19` | category L2 | 0-3419 |
| `domain_d_seq_20` | category L3 | 0-11297 |
| `domain_d_seq_21` | category L4 | 0-5105 |
| `domain_d_seq_22` | large-vocab tag/author | 0 ~ 510K |
| `domain_d_seq_23` | item_id | 0 ~ 674K |
| `domain_d_seq_24` | sparse tag | 0-602, 24 unique |
| `domain_d_seq_25` | sub-action | 0-14, 11 unique |
| `domain_d_seq_26` | **timestamp** | 1.77e9 |

---

## Key Structural Conclusions (modeling hints)

1. **The 4 domains are parallel "behavior streams"**, with multiple same-length columns within each domain → engineering-wise, **pack per domain into dict-of-arrays** to avoid complicating later padding.
2. **Domain C shares the ID space with the target item**, a natural choice for target attention; other domains need **cross-domain mapping** or independent embeddings.
3. **`user_int_feats_62-66 + dense_62-66`** are weighted multi-value category features → **log1p normalization + weighted sum-pooling**.
4. **`user_dense_feats_89-91`** are 3 **dim=10 L2-normalized user embeddings** (validated by std=0.3162), concat directly into the DNN; the corresponding `user_int_feats_89-91` are constant templates and **can be dropped during training**.
5. **`-1` is a unified missing/unknown sentinel** (appears in `item_int_feats_8`, multiple `domain_*_seq` columns); recommend masking it out or encoding as a special token.
6. **`user_int_feats_92-109`** are sparse audience-profile tokens, with high null + small vocab; missing masking is mandatory.
7. **2 user embedding columns** (dim 256 / 320) are already pre-trained vectors; concat directly into the DNN input or use as a query to interact with the item.

---

## Appendix: Analysis Artifacts

| File | Content |
|---|---|
| `analysis_output/scalar_columns.csv` | Full statistics of 48 scalar columns |
| `analysis_output/int_array_columns.csv` | Statistics of 57 int array columns (incl. length and value range) |
| `analysis_output/float_array_columns.csv` | Statistics of 10 float array columns |
| `analysis_output/aligned_pairs_check.csv` | Length-alignment check of 8 int/dense column pairs |
| `analysis_output/domain_seq_summary.csv` | Sequence overview of the 4 domains |
| `analysis_output/feats_89_90_91_check.png` | Frequency histograms and dense distribution plots of `user_int/dense_feats_{89,90,91}` (used to validate the constant-template + L2 unit-vector hypothesis) |
