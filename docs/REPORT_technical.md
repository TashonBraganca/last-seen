# Last Seen: searching for a missing child from day into night

Global AI and Robotics Hackathon 2026, AI/ML domain. Team: Tashon Braganca (perception), Prajwal (search and planning).

## Summary

At night, "we checked that camera and she was not there" means almost nothing. We measured how much it means. A person 48 to 64 pixels tall in a street-lit colour frame is detected 16% of the time on real street footage. In separate tests on darkened daylight crops, a person that size is matched to a daytime photo 5% of the time. On infrared the numbers are 11% and 4%. A search map that treats a night-time "not seen" like a daytime one removes 57% of a route's weight for each miss. The evidence supports removing under 1%.

Last Seen is a search system built around that fact. It keeps a probability map over the child's possible routes on a real street and rail map (Diva to Badlapur, Thane district). Every piece of evidence updates the map with a weight that depends on the light at that camera at that hour and on how many pixels tall the child would be. It then ranks the next actions: which camera owners to query, which footage to pull before it is overwritten, and where to send people. A human approves every action.

We trained and tested every perception number on public data with locked plans, frozen evaluators and held-out test sets. Several of our own ideas failed those tests, and we report them. In simulation the planner matches a careful human dispatcher on development and held-out seeds. Our pre-set rule for that outcome says to lead with the measurements, so this report does.

## 1. The problem, through one real case

On the evening of 28 May 2026 a seven-year-old girl went missing in Diva, Thane. Police formed six teams. Over two days they went through recordings from 948 cameras. The footage showed her boarding a local train at Diva with an unidentified man, changing at Ambernath, and getting off at Badlapur at 12:17 am on 31 May. She was found safe in a house in Badlapur (PTI via Siasat, 4 June 2026).

The case shows the brief's hardest line in practice. The search started in daylight and ended after midnight. The trail switched from walking to trains. The child was with an adult. Most cameras belonged to shops, housing societies and the railway, each with its own recorder, clock and retention period. And the people doing the work spent most of their effort reviewing footage by hand.

It is one case. It sets the scene and gives us no rates.

### What the brief demands, line by line

| Line in the brief | What the system must do |
|---|---|
| One frame from one camera | Extract every usable cue from one frame, and know which cues will not survive the night (colour) or a change of clothes |
| Thousands of cameras, many owners | Work without central access: send scoped search requests to owners, and plan around footage that must be fetched by hand before it is overwritten |
| You do not know what time it is | Read the light regime from the frame (section 6.1), which narrows the hour to day, dusk or night. Until a responder confirms the hour, use the night tables, which never over-trust a miss. Treat the camera's clock overlay as a hint with an offset |
| It may run through day and night | Change what the system trusts as the light changes: detection, matching, which owners are reachable, where to send people |
| Find the child and decide where to look next | Two outputs: candidate sightings for human review, and a ranked list of next actions |
| Behave sensibly when things go wrong | A defined response to each failure (section 8) |

### Ten hidden problems and the assumptions we defend

| # | Problem | Convenient assumption | What we assume instead |
|---|---|---|---|
| 1 | Night changes detection, matching, shop hours and train frequency at once | One detection rate for all hours | Detection and matching measured per light regime and pixel height (section 6) |
| 2 | "Checked, not seen" is weak evidence, weaker at night | Not seen means not there | A route loses weight only in proportion to the chance it would have been seen |
| 3 | Most cameras are private and offline | Central access to every camera | About 10% police cameras (Hyderabad: 16,000 of about 166,000, Telangana Today, Nov 2025); the rest need an owner's cooperation |
| 4 | Too few pixels on a child | Faces are identifiable | A 2 MP camera with a 100° lens at 15 m puts about 54 px on each metre: a 1.1 m child is about 59 px tall and the face about 7 px wide. Identification needs 40 px across a face (IEC 62676-4). We do no face recognition |
| 5 | False alarms at city scale | A "99% accurate" matcher is fine | 1% false positives on 1,000 cameras seeing 1,000 people each is 10,000 alerts. Thresholds are set per light regime and the system never says "match" |
| 6 | Clothes change; school uniforms look alike | Clothing colour identifies the child | Colour is unreliable at night (we measured it); the identity likelihood ratio is capped when look-alikes are common |
| 7 | Capture time unknown; clocks disagree | Overlay timestamps are true | Private recorder clocks get an offset prior and wider review windows |
| 8 | The last-seen frame may be wrong | The first frame is ground truth | 7.5% of route samples start at a nearby station and take over if later evidence contradicts the frame; home or school starts are designed |
| 9 | The child may be with an adult and take a train | A lost child wandering on foot | Walking and rail on the real line with an assumed timetable; a road departure leaves the corridor and is kept as outside weight |
| 10 | A tool that finds one child can track anyone | Good intentions suffice | Case-scoped, expiring requests; owners keep their raw video; no face recognition; a human approves every task |

**A gap we cannot close: we have no footage of children.** Every identity dataset we used is adults. Pedestrian detectors miss children 20.14% more often than adults on road datasets (arXiv 2308.02935).

## 2. What other entries built, and where we differ

The overall shape of a probability map, ranked cameras and human review is not new. Other entries in this hackathon describe it on paper, with assumed detection rates, and leave measured rates and day-and-night matching for future work.

We measured them. Detection and matching are measured per light regime and pixel height on real labelled data, and those numbers drive the planner on a real OpenStreetMap corridor. Where a measurement contradicts a common design choice, we say so. Brightening night footage before detection is one example: it did not help enough to keep (section 6.1).

## 3. System design

```
                     PERCEPTION                                  SEARCH
 last-seen frame -> frame reader: light regime,                OSM corridor + camera registry
                    appearance embedding                       (owner type, night mode, hours,
                    detection by light and size  ---+           retention)
                    matching by light and size   ---+--> tables day/night city clock
                    calibration (POD, LR, review-list size)    belief map over route samples
                    owner node: runs detection and matching    planner: owner queries, footage
                    on its own footage, returns top 5          pulls, preservation, field teams
                                                               evidence log with replay
                                                               command console (web)
                                    responders approve every action
```

**Perception lane.** It turns pixels into calibrated numbers. The frame reader classifies the light regime of the last-seen frame and computes its appearance embedding. Detection and matching are measured on public datasets per light regime (day, dusk, street-lit night, infrared) and per pixel height. A calibration step turns the scores into three tables the search lane consumes:
- `pod_table`: probability of detection and of recognition per regime and height.
- `lr_table`: likelihood ratios per regime and height. A likelihood ratio says how many times more likely a match score is for the real child than for a stranger.
- `conformal`: how long a review list must be, per regime, to contain the true person 90% of the time.

**Owner node.** Raw video never leaves the camera owner. The system sends a signed, expiring query packet (case ID, time window, embedding) to an owner's node. The node is meant to run detection and matching locally and return at most five candidates with scores. What we built is the protocol: packets are signed with HMAC-SHA256, a tampered or expired packet is refused, and the returned list is checked for case, camera, time window and size (`search/bridge.py`). The local node in the demo returns one fixed test candidate. It does not run the detector yet.

**Search lane.** It keeps the belief and plans:
- The **corridor graph** comes from OpenStreetMap: nine stations from Diva to Badlapur, walking streets within 2 km of each, and the rail line.
- The **camera registry** holds 360 simulated cameras with owner type, night mode, opening hours and footage retention.
- The **city clock** gives each camera's light regime at any minute, from sun position, street lighting and shop hours.
- The **belief map** is a set of weighted route samples (particles). Each is one way the child could have moved, on foot or by train. A road departure leaves the mapped corridor and is kept as outside weight.
- The **planner** ranks next actions under team and reviewer budgets.
- The **evidence log** is append-only. Retracting a confirmed sighting replays the log, and every field task that depended on it is flagged for withdrawal until a responder acknowledges it.
- The **console** is a local web app. It shows the map, the queue and the evidence log, and nothing happens without an approval click.

### The first ten minutes, worked through

A responder gets one frame from a shop camera near Diva station. The overlay says 21:40, but the shop's recorder clock is not trusted.

1. **Light first.** The frame reader labels the frame as street-lit night. Until someone confirms the hour, the design holds the night tables, so a miss counts for little. (The classifier is built as a separate step; the console loads its output from a case card.)
2. **A team moves at once.** A field team goes to the last-seen zone. This needs no footage. (Built.)
3. **Hold the footage.** The console ranks preservation requests by route weight and time left. The responder phones the railway control room and the two nearest housing societies to keep their recordings. (Ranking built; the calls happen outside the system.)
4. **Fix the clock.** Someone at the shop photographs the recorder screen next to a phone showing the real time. The operator enters the offset and the case replays. (Offset entry and replay built.)
5. **Closed shop.** The shop next door is shut until 09:00. Its camera stays unknown, never "not seen", and its pull is scheduled for opening time. (Built.)
6. **Review where it pays.** Reviewers start with lit station-platform footage. Small, distant cameras wait. (Built into the planner's review cost.)

## 4. The core rule: light-aware negative evidence

For each route sample `i` that passes camera `c` at time `t_i`:

```
POD_c(t) = P(in view) × P(detected | light at t, pixel height) × P(recognised | light at t, pixel height)

reviewed footage, child not seen:   w_i ← w_i × (1 − POD_c(t_i) × P_cover_i)
footage unavailable or offline:     w_i unchanged      (unknown is not "not seen")
confirmed sighting with score s:    w_i ← w_i × (1 + (LR(light, height, s) − 1) × K(t_i − t_obs))
```

`P_cover` is the chance the reviewed window covers the true passage time. It falls below 1 when the camera clock is untrusted. `K` is a narrow time kernel of about two minutes.

Here is the rule with our measured tables, for a child 48 to 64 px tall and ignoring `P(in view)`:

| Light | P(detected) | P(recognised) | POD | Route weight kept after "not seen" |
|---|---|---|---|---|
| Day | 0.80 (assumed, see limits) | 0.71 | 0.57 | 43% |
| Dusk | 0.48 | 0.27 | 0.13 | 87% |
| Street-lit night | 0.16 | 0.05 | 0.008 | 99.2% |
| Infrared | 0.11 | 0.04 | 0.004 | 99.6% |

A map that uses the daytime value at every hour removes 57% of a route's weight on each night-time "not seen". Two such reviews remove more than 80%. Ours removes under 1%, because at that height and light the footage was unlikely to show her. Night-time effort is better spent on lit chokepoints such as station platforms, footage from closer cameras, and people on the ground.

![Share of a route's weight removed by one "not seen", by light](media/gallery/03_not_seen.png)

## 5. How we measured, and how we kept ourselves honest

Every experiment that produced a number in this report followed the same protocol:
- **The plan came first.** It was written and hash-locked before training or testing, with predictions and kill rules.
- **The evaluator was frozen** (read-only, hash recorded) before any run.
- **Test sets were held out by group:** whole video sequences for detection, whole identities for matching. We checked overlap at the image level too (file hashes and perceptual hashes).
- **Thresholds and checkpoints were chosen on validation data** carved from the training set, never on test.
- **Intervals are bootstrap 95% confidence intervals over the independent unit:** the 7 test sequences for detection, the 750 test identities for matching.
- **Warnings were logged, and the held-out sweep stopped at its first warning.** A result that improved too much, or two arms that came out identical, was checked before we went on (the night tie in section 7 is one).

Three times this protocol killed an idea we liked: brightening night frames (section 6.1), night augmentation (6.2) and query-specific weighting (6.3).

Compute: one RunPod L40S and one Google Cloud A100 40 GB.

## 6. What night does to detection and matching, measured

### 6.1 Detection: night cuts colour recall, and small people are rarely found

Detector: RF-DETR Large (Apache 2.0, 704 px input), trained on COCO. Data: LLVIP, 15,488 paired colour and infrared frames from street cameras at night, with person boxes. Test set: 3,463 frames, 8,302 people, from 7 sequences never used in training. The score threshold (0.55) was fixed on validation.

| Detector | Recall | False alarms per frame | AP50 |
|---|---|---|---|
| Colour camera, as trained on COCO | 0.675 [0.564, 0.755] | 0.067 | 0.867 |
| Infrared camera, as trained on COCO | 0.572 [0.493, 0.643] | 0.032 | 0.834 |
| Infrared, fine-tuned on LLVIP (3 seeds) | 0.882 to 0.922 | 0.056 to 0.064 | 0.963 to 0.972 |

**One camera at dusk shows the day-to-night drop directly.** Test sequence 26 runs from daylight into darkness on a single camera. On the colour image, recall falls from 0.913 in daylight to 0.729 at night. On the infrared image of the same scene, the fine-tuned detector holds at 0.911 by day and 0.881 at night.

![Detection recall by person height and light](../results/detect/recall_by_height_regime.png)

**Small people are the real problem.** Below 64 px tall, recall is 8% on colour and 7% on infrared, and 13% after fine-tuning. A second thermal dataset (KAIST, Korea) shows the same cliff: 14% recall at 48 to 64 px. In the street geometry of section 1, a child at 15 m is about 59 px tall, right on that cliff.

**Fine-tuning helped on LLVIP, and the original model transfers better.** About half of the jump in infrared recall at the fixed threshold came from the fine-tuned model simply scoring higher. At a matched rate of 0.05 false alarms per frame, the real gain is 16 points (0.705 to 0.866). Then we tested the same model on KAIST, where 63% of people are under 64 px and filmed at eye level instead of from above. There the fine-tuned model was much worse than the original: AP50 0.322 against 0.511, and 0.281 and 0.285 for two seeds trained one epoch longer. More LLVIP training made transfer worse in all three seeds. **So our planner tables use the original COCO model for infrared.**

**Brightening night frames did not help enough to adopt.** Gamma correction added 2.6 points of recall (interval crosses zero), and CLAHE added 0.4. Our pre-set bar was 3 points. Cutting frames into tiles helped the original infrared model on small people but made the fine-tuned model raise 17 times more false alarms. Neither is in the pipeline.

**The light regime can be read from the frame.** A six-feature logistic classifier (brightness, saturation, channel agreement, dark-pixel share, bright-blob count and area) labels held-out frames as day, street-lit night or infrared with 90.9% accuracy. It also mislabels 71% of greyscale daytime frames as infrared. The daytime examples are Market-1501 person crops and the night examples are LLVIP street frames, so part of the 90.9% may come from that dataset difference. So greyscale alone is weak evidence that a camera is in night mode, and the system asks for a second cue.

### 6.2 Matching a daytime photo at night: large gains on simulated night, real thermal still open

Matching uses CLIP-ReID (ViT-B/16), trained on MSMT17 and tested on Market-1501 (750 people the model never saw, 3,368 query images, 15,913 gallery images). Market-1501 has no night footage, so we made night versions of the gallery images. Greyscale stands in for infrared, gamma darkening with noise stands in for dim street light, and we combine them. **These are stand-ins, not real infrared.**

How much the night stand-ins cost, in mAP for the original model:

| Gallery condition | 32 px | 48 px | 64 px | 128 px |
|---|---|---|---|---|
| Clean daylight | 33.6 | 42.5 | 48.0 | 50.3 |
| Dim | 6.2 | 11.5 | 19.1 | 36.2 |
| Greyscale | 6.2 | 12.0 | 18.4 | 23.1 |
| Dim and greyscale | 1.2 | 2.4 | 4.7 | 12.2 |

At 48 px in dim greyscale, the right person is the top match 5.4% of the time, against 75.3% for clean full-size images.

**Training with night augmentation gave a large gain we do not trust as a headline.** We fine-tuned CLIP-ReID on Market-1501's training identities, once plainly and once with night augmentation, two seeds each. On the dim greyscale test cells, night augmentation added 26.4 mAP [25.3, 27.5]. But its training transforms are the same family as the test transforms, so the model partly learned to undo our own darkening. On night-style damage it never saw in training, the gain shrank: +0.3 mAP on an imitation of infrared illumination, and +2.8 to +7.8 under sodium street lamps. It also cost 1.07 mAP on clean daytime images [-1.56, -0.61]. Our pre-set limit was 1.0, so by our own rule the night-augmented model is rejected.

**On real thermal footage, matching is still open.** LLVIP's paired colour and thermal frames show the same person at the same instant, mostly at night. Among 5,262 such pairs, the right person was the top match 0.42% of the time for the original model, 0.30% for the night-augmented one, and 1.31% for a model trained on infrared re-identification (AGW). All are far too low to rely on. Thermal cameras record heat, not the reflected near-infrared light most CCTV night modes use, so this does not prove CCTV night matching fails. It does mean we have no evidence that it works, and the system caps every infrared match at a likelihood ratio of 3.

**A stronger off-the-shelf model helps, but does not change the picture.** We compared four models trained elsewhere, choosing the winner on validation identities before testing. SOLIDER (Swin-Small) won every one of the 20 test cells. On the four night cells (greyscale and dim greyscale, at 48 and 64 px) it averaged 22.65 mAP against 9.39 for CLIP-ReID, a paired gain of 13.3 [12.4, 14.1]. On clean images it scored 71.22 against 50.30. At 48 px in dim greyscale it still finds the right person first only 19% of the time.

**A confirmed sighting helps the next search.** On dim greyscale 64 px crops, adding a true match from the top 20 to the query raised SOLIDER by 7.70 mAP [7.03, 8.42], with every image from the confirming camera excluded. A true match was in the top 20 for 69.4% of queries. We used labels to pick it, so this assumes the reviewer picks correctly.

**Clothing colour is unreliable at night.** On dim greyscale crops at 48 px, a zero-shot classifier (SigLIP 2) naming the upper-body colour falls to chance (12.5% averaged over colours) and is confidently wrong on 83% of crops. It mostly answers "black". For lower-body colour it is confidently wrong on 47%. The system drops colour as evidence once a camera's light regime is not daylight.

### 6.3 A training-free fallback

We also tried a method that needs no training. It renders 32 simulated night versions of the query photo, averages their embeddings, centres the result against the gallery, and then down-weights directions where the 32 versions disagree. The last step was the new part, and we set a bar of +1.5 mAP for it before running.

| Method (mean of dim greyscale and dim near-infrared stand-ins, at 48 and 64 px) | mAP | Right person in top 10 |
|---|---|---|
| Clean query as is | 2.95 | 24.0% |
| Single greyscale, resized query | 4.76 | 35.1% |
| Mean of 32 simulated night views | 5.70 | 39.7% |
| Plus centering | 6.23 | 41.1% |
| Plus shared whitening | 7.06 | 43.9% |
| Centering plus query-specific weighting (the new part) | 6.37 | 41.2% |

Added on top of centering, the new part gave 6.37 against 6.23, a gain of 0.14 mAP, short of its bar. Shared whitening without it did better. We report the null and keep the simple steps as a fallback that needs no training.

### 6.4 What goes into the planner

From these results we chose the conservative tables. They use the original COCO detector for infrared, because the fine-tune did not transfer, and the original matcher for recognition, because real thermal matching is near chance and the night-augmented model failed our clean-image rule. The optimistic alternatives are kept in the same files for comparison.

The likelihood ratios and review-list sizes come from a different source: the night-augmented matcher. We had no time to recompute them with the original matcher, so they are optimistic, and real night lists may be longer. Review-list sizes that keep the true person in the list 90% of the time, measured on held-out identities at 64 px:

| Light | Mean list length | Measured coverage |
|---|---|---|
| Day | 9 | 0.90 |
| Dusk | 11 | 0.91 |
| Street-lit night | 31 | 0.91 |
| Infrared | 64 | 0.94 |

At 32 px the street-lit night and infrared lists grow past 1,000 images. One more caveat on the likelihood ratios: score bins below a similarity of about 0.93 held no data, and add-half smoothing set them near 13, above their neighbours. The simulation's fixed candidate score of 0.83 falls there, so simulated sightings count more than they should. A monotone fit would fix it. The planner uses the 64 px lengths, with a time-of-day multiplier, to budget reviewer time, so a small, distant camera at night costs much more review time than it is worth.

## 7. How the planner compares with a careful dispatcher

We compared four strategies in simulation on the real corridor:
- **B0:** an expanding search ring.
- **B1:** a rival-style map that uses one detection rate for every hour.
- **B2:** a careful dispatcher who discounts night-time misses and checks stations periodically.
- **Ours:** the light-aware planner.

The measure is the share of runs in which a field team reaches the child within 120 minutes of the report. Camera sightings move the map; only a team on the spot counts as contact. Each cell is 500 paired episodes on the development seeds, run with the measured tables of section 6.4. Intervals are paired bootstrap 95% intervals.

| Search starts | Teams | B0 | B1 | B2 | Ours | Ours minus B2 |
|---|---|---|---|---|---|---|
| 15:00 | 1 | 6.6% | 27.8% | 27.8% | 27.8% | 0.0 [-0.6, +0.6] |
| 18:30 | 1 | 6.6% | 27.8% | 28.0% | 27.8% | -0.2 [-2.0, +1.6] |
| 23:00 | 1 | 6.6% | 25.6% | 27.8% | 27.8% | 0.0 [0.0, 0.0] |
| 15:00 | 2 | 7.4% | 36.0% | 36.0% | 35.8% | -0.2 [-1.4, +1.0] |
| 18:30 | 2 | 7.4% | 36.0% | 33.8% | 36.2% | +2.4 [+0.8, +4.0] |
| 23:00 | 2 | 7.4% | 36.2% | 36.2% | 36.2% | 0.0 [0.0, 0.0] |

(Two reviewers. One and four reviewers give the same picture, within 0.4 points.)

**The planner matches a careful dispatcher.** The one positive cell, dusk with two teams, is +2.4 points. That is below the 3-point margin we set before running. At night, ours and B2 reach exactly the same contact rate in every episode. With the measured tables, a night-time camera review is worth almost nothing (section 4). Camera reviews stop deciding the outcome, field teams decide it, and both planners' teams make the same contacts at the same times. On development seeds, with one team at night, both beat the rival-style map (B1) by 2.2 points. The expanding ring (B0) covers little ground in two hours and reaches only 7%.

**Held-out seeds give the same picture.** We ran the untouched held-out seeds (741101, camera layout 87103) once, at the end. At 23:00 with two reviewers, ours and B2 tie again: 27.8% and 27.8% with one team, 36.0% and 36.0% with two. The rival-style map B1 does slightly better on these seeds, 28.0% and 37.0%, so the 2.2-point lead over B1 seen in development does not hold. The held-out run then stopped at a gate we set in advance: any strategy beating the expanding ring by more than 20 points halts the run for inspection. Ours beats it by 23 and 29 points, because the ring is weak. We left the gate as written, so the other held-out cells are unrun (`results/search/held1.json`, `held2.json`).

We fixed a rule in advance: if the planner's margin over B2 is under 3 points, the report leads with the perception measurements. That applies in both team settings, which is why this report is ordered the way it is.

Two cautions about the simulation:
- **Why the two tie at night.** The planner's field-team rule gives a bonus to zones that no camera covers well, meaning detection chance under 0.3 (`search/planner.py`, `field_score`). At night no reachable camera gets near that (the highest we found in the 23:00 sweeps is 0.037), so every zone gets the bonus and it cancels out. That removes the main difference between the two team rules. The remaining ones, a small station bonus against periodic station checks, pick the same destinations: a re-run of all four night cells shows identical field destinations and first-contact times in 500 of 500 episodes. A threshold relative to the hour's best camera would keep the bonus working at night. We found this at the deadline and did not change the planner after seeing held-out results. Changing the number of reviewers also moves results by at most 0.4 points, which suggests reviewer capacity is not what limits the plan.
- **The simulation sets its own parameters.** These include camera placement, owner access, movement speeds and a 55% chance that a team meets the child when both are in a zone. It shows the mechanism, not field performance.

## 8. When things go wrong, and other edge cases

"Built" means it runs in the repository today. "Designed" means the behaviour is specified and the data fields exist, but the code path is not written yet.

| Situation | What the system does | Status |
|---|---|---|
| Light drops to dusk or night mid-search | Each camera's regime switches at its own minute; detection, recognition and review-list tables switch with it; effort shifts to lit chokepoints and ground teams | Built |
| A camera switches to infrared | The applied likelihood ratio is looked up by pixel height and clipped to [1/3, 3] when the camera is predicted to be in infrared. Companion evidence is designed | Built |
| Camera offline or footage missing | Treated as unknown: no new evidence, never "not seen". Known issue: on replay, marking a camera offline also drops its earlier negative reviews | Built |
| Footage about to be overwritten | Preservation proposals are ranked by route weight over time left and rise as the deadline nears. Responders send the request and track the hold | Built (ranking) |
| Owner closed for the night | The pull waits for opening hours; nearby dark zones get more ground-team weight | Built |
| Owner refuses | Treated like offline footage: unknown, no new evidence. Same known issue as offline | Built |
| Camera clock wrong | Untrusted clocks get a fixed offset prior and a query window 60 minutes wider at each end. An operator can enter a measured offset and replay the case. Asking for a photo of the recorder clock is designed | Built |
| A confirmed sighting is later rejected | The log replays; dependent field tasks are flagged for withdrawal until acknowledged | Built |
| Query packet expired or tampered | The owner side refuses it and logs the attempt | Built |
| False-alarm flood | Review lists are sized per light regime under a reviewer-hour budget; the queue shows likelihood ratios, never "match" | Built |
| Look-alike crowd (school uniforms) | If the case card gives a look-alike share, the identity likelihood ratio is capped at its reciprocal. Measuring the local crowd is designed | Built |
| Child changed clothes | Query packets drop the clothing-colour cue at night; the embedding is unchanged. Decaying colour after a change of clothes is designed | Partly built |
| Wrong last-seen frame | 7.5% of route samples start at one of the next two stations and take over if evidence contradicts the frame. Home or school starts from the case file are designed | Partly built |
| Child carried or put in a vehicle | A road departure leaves the mapped corridor and is kept as outside weight. Road routing and a wider height prior for a carried child are designed | Partly built |
| Child goes indoors | No camera covers the route, so no evidence removes it; it keeps its weight until a ground team checks | Built (follows from the rule) |
| Camera pointing elsewhere or moved | `P(in view)` per camera lowers what a miss means; a reviewer can mark the view as not covering the route, which counts as unknown | Partly built |

## 9. Deploying it in an Indian city

- **Most cameras are not police cameras.** In Hyderabad about 10% are. The rest belong to shops, societies and transport operators. Footage often travels by pen drive or phone, so the planner treats every manual pull as a costed task with an access window and a deadline.
- **Footage expires.** Private recorders overwrite in days or hours. The console proposes preservation requests first, ranked by route weight and time left. Responders send them and track the hold.
- **The law may allow it, narrowly.** Processing for the investigation of an offence is exempt under section 17(1)(c) of the Digital Personal Data Protection Act 2023. Our design keeps that scope: every request names a case and expires.
- **Railways matter.** The Railway Protection Force rescued 84,119 children at stations and on trains in seven years (PIB, July 2024). Stations are lit, staffed and well covered, which makes them the best night-time chokepoints, and the planner weights them that way.
- **Reading all the footage is too slow, so the planner chooses.** On one L40S, RF-DETR Large takes 34 to 46 ms for a colour and thermal frame pair; the time for each pair is printed on every frame of the demo video. Our full demo loop, with drawing and saving, took 96 ms a pair (533 pairs in 51.3 s, `docs/media/realtime_timing.json`). At that speed, one hour of one camera sampled once a second takes about 3 minutes. One hour from each of the 948 cameras in the Thane case would take one GPU about 45 hours.
- **People decide.** The system ranks and explains. A responder approves every query, pull and field task.

## 10. Misuse

A tool that finds one child can be turned on anyone. Delhi Police reported its face-recognition system as about 2% accurate in missing-children cases (Business Standard, January 2019); the same kind of system was later used on protest crowds. Our design limits misuse in four ways:
- Raw video stays with its owner.
- Every query is tied to a case and expires.
- There is no face recognition.
- The output is a likelihood ratio for a human to judge, never a "match".

None of this prevents misuse by a determined operator. It makes misuse visible: the evidence log is append-only, and the design keeps a log on the owner side too.

## 11. Limitations

- **No child footage.** All identity data is adults. Market-1501's "teenager" label means university students, and only 2 of its 750 test identities are labelled young.
- **Night matching is measured on stand-ins.** Greyscale and dimmed daylight images are not infrared. On real thermal pairs, matching was near chance for every model.
- **The daytime detection row is assumed.** LLVIP has no full daytime set. The dusk row is interpolated between day and night.
- **LLVIP people are large.** The median test person is 247 px tall and only 123 of 8,302 are under 64 px. The small-person numbers rest on thin data, which KAIST supports but does not replace.
- **The cameras, timetable, owner behaviour and movement model are simulated** on a real map. The planner comparison shows a mechanism, not field performance.
- **One anchor case.** The Thane case sets the scene. It provides no rates.
- **Owners always cooperate in the simulation.** Each private owner hands over footage 5 to 40 minutes after a request, and none refuses (`search/registry.py`). Refusals would slow the plan and push more weight onto ground teams.
- **The simulated planner is told the start time.** In use it would read the light regime from the frame and hold the night tables until a responder confirms the hour.

## 12. Reproducing the work

The repository contains the search lane, the perception code, summary results, selected per-item outputs and the three measured tables. Re-running perception needs the original data and weights. The README lists the commands. The unit tests and the browser state tests run without a GPU. Each perception result folder has its locked plan and the evaluator's hash. Per-item outputs are included except 44 large score arrays and 9 per-item tables, left out for size and listed in `RUN_LOG.md`.

## Sources

- Thane case: PTI via Siasat, 4 June 2026, https://www.siasat.com/missing-girl-found-safe-after-police-scan-footage-from-948-cctv-cameras-3482396/
- Hyderabad camera counts: Telangana Today, 27 November 2025.
- Child detection gap: arXiv 2308.02935.
- Pixels needed to identify a face: IEC 62676-4, via the Axis whitepaper on pixel density.
- RPF child rescues: PIB, 17 July 2024, https://pib.gov.in/PressReleasePage.aspx?PRID=2033823
- Delhi face recognition accuracy: Business Standard, 30 January 2019.
- Datasets: LLVIP; KAIST Multispectral Pedestrian (test set); Market-1501; MSMT17. Models: RF-DETR (Roboflow), CLIP-ReID, SOLIDER, PersonViT, TransReID-SSL, AGW, SigLIP 2. Map: © OpenStreetMap contributors, ODbL.
