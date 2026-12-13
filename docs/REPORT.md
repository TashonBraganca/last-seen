# Last Seen: finding a missing child when the light runs out

Global AI and Robotics Hackathon 2026, AI/ML domain. Team: Tashon Braganca (perception), Prajwal (search and planning). Code: https://github.com/TashonBraganca/last-seen. Every number below has a results file behind it; the long version with all of them is [REPORT_technical.md](REPORT_technical.md).

## The short version

A police officer reviews a shop camera at 11 pm and writes "child not seen". How much should that note count?

At night, almost nothing. We measured it. A child 48 to 64 pixels tall on a street-lit colour camera is spotted by a modern detector 16% of the time. On a thermal camera, 11%. So a night-time "not seen" is mostly a camera that could not see.

Most search maps treat that note like a daytime one and quietly cross the street off. Last Seen does not. It keeps a map of where the child could be, and every camera check moves that map only as much as that camera, at that hour, could have seen. Then it suggests what to do next: which camera owners to call, which footage to save before it is overwritten, and where to send people. A person approves every step.

## 1. One real case, and what the brief is really asking

On 28 May 2026 a seven-year-old girl went missing in Diva, near Mumbai. Six police teams went through footage from 948 cameras over two days. They traced her onto a local train with a man, through a change at Ambernath, to Badlapur, where she got off at 12:17 am. She was found safe (PTI via Siasat, 4 June 2026).

That one case contains most of the brief. The search started in daylight and ended after midnight. The trail moved from streets to trains. Most cameras belonged to shops, housing societies and the railway, each with its own recorder, clock and deletion schedule. And people spent most of their time watching footage by hand.

Here is what we took from the brief, and the easy assumptions we refused:

- **One frame from one camera.** Pull every useful clue from it, and know which clues die at night. Colour dies first.
- **Thousands of cameras, many owners.** There is no central login. About 10% of cameras in a city like Hyderabad belong to the police (16,000 of about 166,000, Telangana Today, Nov 2025). The rest need a phone call, a visit or a pen drive.
- **You do not know the time.** The frame itself tells you whether it is day, dusk or night. Recorder clocks lie, so their timestamps are treated as hints.
- **Day and night.** Detection, matching, shop hours and train frequency all change at once when the sun sets.
- **Faces will not work.** A 2 MP camera 15 m away puts about 59 pixels on a 1.1 m child, and about 7 pixels across the face. Identifying a face needs 40 (IEC 62676-4). We use no face recognition.
- **False alarms swamp people.** A matcher that is wrong 1% of the time, on 1,000 cameras each seeing 1,000 people, makes 10,000 alerts. So the system never says "match". It ranks, and shows how strong the evidence is.
- **The child may not be alone.** Route guesses include walking and taking trains with an adult.
- **A tool that finds one child can track anyone.** Requests name a case and expire, owners keep their video, and a human approves each step.

One gap we cannot close: **we have no footage of children.** Every identity dataset we could use shows adults. Pedestrian detectors already miss children 20.14% more often than adults (arXiv 2308.02935).

![Daylight: the detector on a colour and a thermal camera at once](media/gallery/01_day.png)

![The same camera after dark](media/gallery/02_night.png)

## 2. How it works

```
 last-seen frame --> what light is it?       street and rail map, Diva to Badlapur
                     what does she look like?  + every camera: owner, night mode,
                                                 opening hours, how long it keeps video
 measured on real data:                     --> map of where she could be
   how often a camera spots a person,           (thousands of route guesses)
   by light and by size                     --> suggested next steps, ranked
   how often a photo is matched, same way       (call owner, save footage, send team)
                                                    |
                                     a responder approves every step
```

The **perception side** turns pixels into honest numbers: how likely a camera is to spot and recognise a person, for each light level (day, dusk, street-lit night, infrared) and each size in pixels.

The **search side** keeps thousands of guesses of where the child went, on a real OpenStreetMap corridor of nine stations from Diva to Badlapur and the streets within 2 km of each. It holds 360 cameras with an owner type, night mode, opening hours and retention. A city clock knows which cameras are dark at any minute. Every event goes into an append-only log, so withdrawing a wrong sighting replays the case and flags every field task that relied on it. A local web console shows the map and the queue, and nothing happens without a click.

The cameras belong to their owners, so the system sends them a signed query that expires in five minutes, and the owner's side checks it before answering. That handshake is built and tested. The owner-side detector is not: in the demo, the owner returns one fixed test answer.

### The first ten minutes, worked through

A responder gets one frame from a shop camera near Diva station. The overlay says 21:40. Nobody trusts the shop's recorder clock.

1. **Light first.** The frame reads as street-lit night, so a missed sighting will count for little. (The light reader is built as its own step; the console loads its answer from a case file.)
2. **A team moves at once.** It goes to the last-seen spot. No footage needed. (Built.)
3. **Save the footage.** The console ranks which recordings will be deleted soonest along the likely routes. The responder calls the railway control room and two housing societies to keep theirs. (Ranking built; the calls happen by phone.)
4. **Fix the clock.** Someone photographs the recorder screen next to a phone showing real time. The operator types in the difference and the case replays. (Built.)
5. **Closed shop.** The shop next door opens at 9 am. Its camera stays "unknown", never "not seen", and the pull waits for morning. (Built.)
6. **Review where it pays.** Reviewers start with lit station platforms. Small, far-away cameras wait. (Built into the planner's cost.)

## 3. The rule at the centre: a miss only counts as much as the camera could see

For each guessed route that passes a camera, the chance that the camera would have shown the child is:

```
chance of spotting = chance she was in view × chance the detector finds her × chance she is recognised
```

If the footage is reviewed and she is not there, that route keeps `1 − chance of spotting` of its weight. If the footage is missing or the camera was off, nothing changes. "Unknown" is not "not seen".

With our measured numbers, for a child 48 to 64 pixels tall:

| Light | Found by detector | Recognised | Chance of spotting | Route weight kept after "not seen" |
|---|---|---|---|---|
| Day | 80% (assumed) | 71% | 57% | 43% |
| Dusk | 48% | 27% | 13% | 87% |
| Street-lit night | 16% | 5% | 0.8% | 99.2% |
| Infrared | 11% | 4% | 0.4% | 99.6% |

A map that uses the daytime figure all night removes 57% of a route on every miss. Two misses and the real route is mostly gone. Ours removes under 1%. At night, effort pays off at lit spots like station platforms, at closer cameras, and on the ground.

![How much one "checked, not seen" should count, by light](media/gallery/03_not_seen.png)

## 4. What we measured

We ran every experiment the same careful way. We wrote the plan and the "kill rule" first, and locked them with a hash. We froze the scoring code. We kept whole video sequences and whole people out of training for testing. The error bars are 95% bootstrap intervals over those held-out sequences or people. This killed three of our own ideas, and we report all three.

### Detection: night hurts, and small people vanish

We used RF-DETR Large, an open detector, on LLVIP: street cameras filming the same scene in colour and thermal, mostly at night. The test set has 3,463 frames and 8,302 people from 7 sequences never used in training.

| Detector | People found | False alarms per frame |
|---|---|---|
| Colour camera, off the shelf | 67.5% [56.4, 75.5] | 0.067 |
| Thermal camera, off the shelf | 57.2% [49.3, 64.3] | 0.032 |
| Thermal, after we trained it on LLVIP | 88 to 92% | 0.056 to 0.064 |

One test camera runs from daylight into dark. On its colour image, the share of people found falls from 91.3% to 72.9%.

![Darkness costs some detections; small size costs almost all](media/charts/detection_light_size.png)

Size matters more than light. Below 64 pixels tall, the detector finds 8% of people on colour and 7% on thermal. A second thermal dataset from Korea (KAIST) shows the same cliff: 14% at 48 to 64 pixels. A child 15 m from a typical camera is about 59 pixels tall, right on that cliff.

![Share of people found by height and light](../results/detect/recall_by_height_regime.png)

**Our thermal training helped at home and hurt abroad.** On KAIST, filmed at eye level instead of from above, our trained model scored 0.32 against 0.51 for the original (AP50, a standard detection score), and more training made it worse. So the system uses the original model for thermal.

**Brightening night frames did not help enough.** Gamma correction added 2.6 points, with an interval that crosses zero, and contrast stretching added 0.4. Our bar was 3 points, so neither went in.

**The frame can tell you the light.** A small classifier labels held-out frames as day, street-lit night or infrared 90.9% of the time. Two caveats. It calls 71% of greyscale daytime frames "infrared", so the system wants a second clue. And its day and night examples came from different datasets, which may flatter it.

### Matching a daytime photo at night: big gains on fake night, real thermal still open

To match a daytime photo of the child against later footage, we used CLIP-ReID, tested on Market-1501: 750 people the model never saw. Market-1501 has no night footage, so we made stand-ins by turning images grey, darkening them, or both. These are imitations of night, not real infrared.

At 48 pixels in dark greyscale, the right person comes first 5.4% of the time. On clean full-size daylight images it is 75.3%.

![Matching score by person size and darkness](media/charts/matching_by_size.png)

- **Training on fake night looked great and failed our own rule.** It added 26.4 points of mAP (a standard matching score) on our stand-ins. But it was partly learning to undo our own darkening: on night damage it had never seen, the gain was +0.3 to +7.8. It also cost 1.07 points on clean daylight images, over our 1.0 limit, so we rejected it.
- **Real thermal matching is an open problem.** LLVIP shows the same person in colour and thermal at the same instant. Across 5,262 such pairs, the right person came first 0.42% of the time for the original model, 0.30% for the night-trained one and 1.31% for a model built for infrared (AGW). Thermal cameras see heat, while most CCTV night modes use reflected near-infrared light, so this does not prove CCTV night matching fails. It does mean we have no evidence it works. The system caps how much any infrared match can count.
- **A stronger model helps.** Of four models trained elsewhere, SOLIDER won all 20 test conditions. On the night conditions it scored 22.65 against 9.39, a gain of 13.3 [12.4, 14.1]. In dark greyscale at 48 pixels it still puts the right person first only 19% of the time.
- **One confirmed sighting helps the next search.** Adding a true match from the top 20 to the query raised SOLIDER by 7.70 points [7.03, 8.42], even with that camera's images removed. That assumes the reviewer picks right.
- **Clothing colour is unreliable at night.** On dark greyscale crops, a colour classifier did no better than guessing (12.5%) and was confidently wrong on 83% of shirts. The system stops using colour once a camera is not in daylight.

We also tried a fix that needs no training: average the query photo over 32 simulated night versions, then clean up the result. The simple steps took the score from 2.95 to 7.06. Our new step, which down-weights what the 32 versions disagree on, added only 0.14 against a bar of 1.5. We dropped it and kept the simple steps as a fallback.

### How long the review lists get

To keep the true person in the list 90% of the time at 64 pixels, a reviewer needs to look at about 9 images by day, 11 at dusk, 31 at street-lit night and 64 on infrared. At 32 pixels, night lists pass 1,000. These lists come from the rejected night-trained model, so real night lists may be longer.

![Review list length by light](media/charts/review_list.png)

## 5. Does the planner help?

We compared four strategies in simulation on the real corridor:

- **Ring:** search outward in rings from the last sighting.
- **Flat map:** a probability map that uses one detection rate at every hour.
- **Careful dispatcher:** discounts night-time misses and checks stations regularly.
- **Ours:** the light-aware planner.

The score is the share of 500 simulated cases in which a field team reaches the child within two hours.

| Search starts | Teams | Ring | Flat map | Careful dispatcher | Ours | Ours minus dispatcher |
|---|---|---|---|---|---|---|
| 15:00 | 1 | 6.6% | 27.8% | 27.8% | 27.8% | 0.0 [-0.6, +0.6] |
| 18:30 | 1 | 6.6% | 27.8% | 28.0% | 27.8% | -0.2 [-2.0, +1.6] |
| 23:00 | 1 | 6.6% | 25.6% | 27.8% | 27.8% | 0.0 [0.0, 0.0] |
| 15:00 | 2 | 7.4% | 36.0% | 36.0% | 35.8% | -0.2 [-1.4, +1.0] |
| 18:30 | 2 | 7.4% | 36.0% | 33.8% | 36.2% | +2.4 [+0.8, +4.0] |
| 23:00 | 2 | 7.4% | 36.2% | 36.2% | 36.2% | 0.0 [0.0, 0.0] |

![Search starting at 23:00](media/charts/planner_night.png)

Our planner matches a careful dispatcher. Its best result is +2.4 points at dusk with two teams, under the 3-point bar we set before running, so this report leads with the measurements. On fresh held-out cases at 23:00, it ties the dispatcher again (27.8% each with one team, 36.0% each with two), and the flat map edges ahead (28.0% and 37.0%).

**Why they tie at night.** Our planner gives teams a bonus for zones no camera covers well. At night no camera covers anything well (the best reaches a 3.7% chance of spotting), so every zone gets the bonus, it cancels out, and both planners send teams to the same places. A re-run confirmed identical team moves in all 500 night cases. The fix is to measure "covers well" against the best camera at that hour. We found this at the deadline and did not change the planner after seeing the held-out results.

The simulation sets its own camera layout, owner behaviour, walking speeds and a 55% chance that a team spots the child when they share a zone. It shows how the rule behaves. It cannot show field performance.

## 6. When things go wrong

"Built" means it runs in the code today. "Designed" means it is specified but not yet coded.

| Situation | What the system does | Status |
|---|---|---|
| Light falls mid-search | Each camera switches to its night numbers at its own minute; effort moves to lit spots and teams | Built |
| Camera goes to infrared | Any match from it counts at most 3 times for or against | Built |
| Camera off, footage missing, or owner refuses | Counts as unknown, never "not seen". Known issue: on replay this also drops that camera's earlier reviews | Built |
| Footage about to be deleted | Save requests are ranked by route weight and time left | Built (ranking) |
| Shop closed for the night | The pull waits for opening time; teams cover the gap | Built |
| Recorder clock wrong | Wider time windows; an operator can enter the real offset and replay | Built |
| A confirmed sighting turns out wrong | The case replays and dependent field tasks are flagged | Built |
| Tampered or expired query | The owner side refuses it | Built |
| Too many false alarms | Review lists sized per light level within a reviewer-hours budget; the queue shows evidence strength, never "match" | Built |
| Many look-alikes (school uniforms) | Match strength capped by how common the look is | Built (case-wide) |
| Child changed clothes | Colour dropped at night; fading colour after a change is designed | Partly built |
| The last-seen frame is wrong | 7.5% of route guesses start at nearby stations; home or school starts are designed | Partly built |
| Child put in a car | The route leaves the mapped corridor and is kept as "outside" weight | Partly built |
| Child goes indoors | No camera can rule the route out, so it keeps its weight until a team checks | Built |

## 7. Running it in an Indian city

- **Nobody can watch all the footage, so the system chooses.** The detector takes 34 to 46 ms for a colour and thermal frame pair on one GPU. Our demo loop, with drawing, took 96 ms (533 pairs in 51.3 s). At that speed, an hour of one camera sampled once a second takes about 3 minutes. One hour from each of the 948 Thane cameras would take one GPU about 45 hours.
- **Footage disappears.** Private recorders overwrite in hours or days, so saving footage comes before reviewing it.
- **The law may allow it, narrowly.** Processing for investigating an offence is exempt under section 17(1)(c) of the Digital Personal Data Protection Act 2023. Every request names a case and expires.
- **Railways matter.** The Railway Protection Force rescued 84,119 children at stations and on trains in seven years (PIB, July 2024). Stations are lit, staffed and well covered, so they are the best night-time places to look.
- **Misuse is the real risk.** Delhi Police reported its face recognition as about 2% accurate for missing children (Business Standard, January 2019), and similar systems were later turned on protest crowds. Our limits: video stays with its owner, every query names a case and expires, there is no face recognition, and the output is evidence strength for a human, never "match". This does not stop a determined operator. It makes misuse visible in the log.

## 8. Limitations

- **No child footage.** All identity data shows adults.
- **Night matching is measured on imitations.** Real thermal matching is still unsolved.
- **The daytime detection rate is assumed.** LLVIP has no full daytime set; the dusk numbers sit halfway between day and night.
- **Few small people.** Only 123 of 8,302 LLVIP test people are under 64 pixels. KAIST backs the trend.
- **The city is simulated.** Cameras, timetable, owners and movement are invented on a real map. Every owner cooperates within 5 to 40 minutes, and the planner is told the start time.
- **Two tables need a refresh.** The match-strength and review-list tables come from the rejected night-trained model. Score ranges with no data were smoothed to a strength of about 13, and the simulation's fixed score of 0.83 lands there, so simulated sightings count more than they should.
- **One case.** The Thane case sets the scene. It gives no rates.

## 9. Try it yourself

The repository has the search code, the perception code, summary results and the three measured tables. The README lists the commands. The tests and the console run on a laptop with no GPU. The demo video shows the detector running on one night-time camera, colour beside thermal: https://youtu.be/r_ZHEGhn680

## Sources

- Thane case: PTI via Siasat, 4 June 2026, https://www.siasat.com/missing-girl-found-safe-after-police-scan-footage-from-948-cctv-cameras-3482396/
- Hyderabad camera counts: Telangana Today, 27 November 2025.
- Children missed more often by detectors: arXiv 2308.02935.
- Pixels needed to identify a face: IEC 62676-4, via the Axis whitepaper on pixel density.
- Railway child rescues: PIB, 17 July 2024, https://pib.gov.in/PressReleasePage.aspx?PRID=2033823
- Delhi face recognition accuracy: Business Standard, 30 January 2019.
- Data: LLVIP, KAIST Multispectral Pedestrian, Market-1501, MSMT17. Models: RF-DETR, CLIP-ReID, SOLIDER, PersonViT, TransReID-SSL, AGW, SigLIP 2. Map: © OpenStreetMap contributors, ODbL.
