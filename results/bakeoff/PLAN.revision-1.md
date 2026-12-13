# Revision 1 | 13 December 2026, 03:14 IST

Keep the original validation IDs, validation gallery, model settings, test grid and thresholds. Scope the clean mAP alarm to the standard Market test gallery. Inspect the small validation gallery separately if a result crosses 85.

The original evaluator stopped on SOLIDER before it scored any Market test image. SOLIDER reached 85.89 mAP on the 789-crop validation gallery. Keeping all 357 query crops and their embeddings fixed, the same checkpoint and ranker reached 57.50 mAP after adding the other Market train identities as distractors (12,131 total crops, 751 gallery identities). Query and gallery filenames were disjoint. The official weight link identifies the file as MSMT17, its classifier has 1,041 MSMT17 training identities, and all 373 backbone state keys loaded. The diagnostic supports retaining SOLIDER. Its full test score still has the original stop rule. See logs/solider_validation_alarm.log.

Freeze code/bakeoff_v2.py with this revision before resuming. Run validation for all four models again in fresh directories, then select settings and run the same gate. Preserve the first attempt and lock.

