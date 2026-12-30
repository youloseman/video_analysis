<!--
Status: DRAFT, not in content/academy. Sources: E:\PROJECTS\Aero_sim\docs\posts\2026-12-23_road_aero_article_draft.md
(the three road tests) and E:\PROJECTS\Aero_sim\docs\audience_questions.md Q1/Q2/Q5/Q6.

v4, 2026-12-29. v2 was built as "a coach objected, he was right about three things", which reads as
defending ourselves against an outsider; Artur asked for the opposite framing. The four items are
now OUR questions about our own product: what Flapp can and cannot do, nothing published that we
have not checked, three of the four unanswered and in the queue, the fourth tested and offered for
discussion. Ends with a real invitation (run the protocol, send a pair, say where the reasoning is
wrong).

v3 ran to 2179 words and broke [[article-concise-style]] (sections of 2-4 sentences, Artur cut an
earlier article 1150 -> 760). v4 keeps every fact and cuts the prose to ~1400. Style pass applied
from that memory: no em dash, no heading full stops, no "X, not Y" tic, no comma-chained
sentences, U+2212 minus, en-dash ranges, straight quotes, voice "we", the tested person is "the
rider".

Verified facts kept: Barry et al. 2015 and Underwood 2012, Flapp's own blind gaze test on 20 clips
([[flapp-head-down-gaze]]), the what-cancels numbers from app/services/road_cda/analysis.py, the
feature description from app/api/road_test.py. Improvement is phrased as the road checking the
estimate, never as a model that trains itself.

Figures: built by backend/scripts/road_aero_charts.py into
app/static/media/academy/road-aero-test/ (cover, questions, head, laps, cancels, band,
protocol; the ru/ folder beside it holds the Russian set). questions/cancels/protocol and the
[[widget:road-laps]] calculator were added 2026-12-30, when Artur asked for more than charts.
The rider is the app's pictogram rider redrawn, not a trace of anybody. Brand tokens only, brand
fonts from the Tik-tok asset folder, white paper for the in-article three so the dark theme's
invert leaves them on the card, warm paper for the cover like every other cover. The palette was
run through the dataviz validator: blue #2F6DE0 against teal #12B3A6 passes every check on light
(the teal's contrast WARN is covered by direct labels on every mark).

Before this moves to backend/content/academy/road-aero-test.md:
- [ ] Consent for the wheel + head-position tests (the rider behind them). The text names no one.
- [ ] Scott Flathouse's OK for the Kona frame in questions.webp. It is already published, with
      his credit, in /academy/kona-2026-pro-bike-positions; the promise we made was that his
      pictures run in the Kona study, so another article is a fresh ask.
- [x] cover / cover_alt / cover_credit (cover.webp, 1600x900, cover_fit contain).
- [ ] published: "YYYY-MM-DD" - required, test_academy_hub.py sorts research pieces by it.
- [x] Charts in house style: laps.webp, head.webp, band.webp, all captioned in the text.
- [ ] Confirm the contact line. support@getflapp.com is used; the tester Drive folder and protocol
      PDF were not public as of 2026-12-02, so neither is linked.
- [ ] Decide on publishing the reference-set counts (audience_questions Q4: "31 published pairs,
      1 independent road pair", 2026-12-02, probably stale, so no number here).
-->

---
slug: "road-aero-test"
title: "Can You Test Aero on the Road? What Our Laps Could and Could Not See"
description: "Four questions we ask about our own app. Three of them Flapp cannot answer yet, and we say so. The fourth, whether aerodynamics can be tested on a road, we checked against an air sensor: what our laps saw, what they missed, and how many laps each change size needs."
headline: "Road aero tests see big changes, not small ones"
takeaway: "A 10% change shows in 3 laps per setup, a 2% one needs 15"
sample: "3 road tests vs an air sensor"
category: "bike-aero"
sport: "bike"
read_time: 6
kind: "research"
byline: "team"
cover: "/media/academy/road-aero-test/cover.webp"
cover_alt: "Three tests, three verdicts: the disc wheel read 9.6% by our laps against 10.9% on the air sensor, head up 8.5% against 8.4%, and the three helmets, with no sensor, too close to call inside the 2.6% noise"
cover_credit: "Chart: Flapp"
cover_fit: "contain"
cta: "Your drag is already in your ride files."
cta_button: "Check your position"
cta_href: "/app"
sources:
  - author: "Chung, R."
    year: 2012
    title: "Estimating CdA with a power meter (the virtual elevation method)"
    finding: "From power, speed and air density, rebuild the road's elevation profile; the CdA and rolling resistance that make a closed loop end where it started are the rider's. Loops and out-and-backs let wind and gradient errors cancel."
  - author: "Barry, N., Burton, D., Sheridan, J., Thompson, M. & Brown, N. A. T."
    year: 2015
    title: "Aerodynamic performance and riding posture in road cycling and triathlon (Proceedings of the IMechE, Part P, 229(1):28-38)"
    finding: "Monash wind tunnel, one rider pedalling at 12.5 m/s, repeatability 0.5%. Frontal area and drag disagree at the head: eyes down in the drops cut area 1.6% and raised CdA 4.8%; a shrug with the head down cut area 8% and CdA only 2.1%."
  - author: "Underwood, L."
    year: 2012
    title: "Aerodynamics of track cycling (PhD thesis, University of Canterbury)"
    finding: "Wind tunnel, 14 track riders. Head height measured from a photograph explained almost none of the measured change in CdA (R-squared 0.04), the sign of a handlebar change depended on the rider, and position changes were not additive. Repeat noise 1 to 2.5%."
  - author: "Flapp"
    year: 2026
    title: "Own road tests: a disc-wheel swap and a head-position change (with a Notio air sensor), and a three-helmet comparison (without one)"
    finding: "Disc wheel −9.6% by laps against −10.9% by the air sensor; head up +8.5% by laps against +8.4% by the sensor; three helmets −1.9% and −1.0%, inside the ±2.6% per-lap error."
---

We would rather tell you where Flapp stops working than wait until nothing does.

Everything on a Flapp screen has been checked against something outside the app. When a clip cannot be measured properly, the report says so and shows no score at all. That rule costs us plenty of scores, and it is why the numbers that survive are worth arguing about.

## Four questions we keep asking about our own app

1. Can we tell a rider their actual CdA, the number for how much air they push?
2. Can we see pressure and centre of pressure at the saddle, bars and pedals?
3. Joint angles from video are an old idea. Is measuring them worth anything on its own?
4. Can aerodynamics be tested accurately on a road, without a tunnel?

Three of these are still open. The fourth we have tested, twice with an air sensor on the bike as a second opinion. That one is the body of this article, and we would like to think it through with you.

![The four questions on one rider: the air we cannot measure from a phone, the three contact points we cannot read, the joints the camera does measure, and the road pair we did check](/media/academy/road-aero-test/questions.webp)

## The three that are still open

**Your real CdA.** The Aero and watts panel in a bike report is an estimate built from your position: trunk angle, head, elbows. It ranks positions and it never measures air, so it stays relative, with no decimal point that could pass for a measurement. The work on this question is the second half of this piece: road pairs where drag really is measured, used to check the estimate.

**Pressure at the three contact points.** Centre of pressure and the load moving between saddle, bars and pedals need a mapping system on a fit rig. We have looked for an honest proxy from a phone and found none. Here a fitter is doing something we cannot.

**Angles on their own.** A side-on video with joint angles is what good fitters have done for twenty years, in person and better. What a phone changes is who gets it, since most riders will never book a fit at all. The limit of angles is the next section, and it is where question 4 comes from.

[[widget:cta]]

## Why angles cannot answer question 4

A camera measures your shape. Shape and drag agree about your torso and part ways at your head.

- Monash wind tunnel, rider pedalling: **looking down in the drops cut frontal area 1.6% and raised CdA 4.8%** (Barry et al. 2015). Smaller and slower at once. A shrug with the head down cut 8% of area for 2.1% of drag.
- Track riders in a tunnel: **head height read off a photograph explained almost none of the measured drag change**, R-squared 0.04 (Underwood 2012). Across 14 riders the sign of a handlebar change depended on who was riding.
- Our own blind test on 20 bike clips: the face-tilt reading for riders on aero bars looking ahead (51 to 69) sat inside the range for riders looking down (42 to 77). No threshold exists there, so **Flapp does not grade your gaze**. The filming guide asks for eyes on the road.

![Barry et al. 2015: looking down in the drops took 1.6% off frontal area and put 4.8% on CdA, while a shrug with the head down took 8% of area off for 2.1% of drag](/media/academy/road-aero-test/head.webp)

A camera ranks positions and catches the ones clearly out of range. At the head it cannot even rank. For that number, something has to measure the air.

## What the road can see

![Laps needed per setup against the size of the change: 3 at 10%, 4 at 5%, 8 at 3%, 15 at 2% and 54 at 1%. Our disc wheel and head-up tests sat where three laps were enough, the helmet gaps did not](/media/academy/road-aero-test/laps.webp)

| Change in CdA | Laps per setup, no air sensor | What it looks like |
|---|---|---|
| 10% | 3 | Disc against alloy wheels, head up against tucked |
| 5% | 4 | A big position change |
| 3% | 8 | A good helmet swap |
| 2% | 15 | Most helmet swaps |
| 1% | 54 | Socks and shoe covers are out of reach |

One lap of ours varies by about 2.6% in CdA. A change counts as real when it clears the 95% band of its own standard error, and that error comes from the same few laps, so a smaller change needs more of them. Two laps per setup is the floor.

Treat the table as a filter on what is worth testing. It came off our roads, on our mornings.

## Three tests, three answers

**Disc wheel: seen.** A pro triathlete we work with rode one 6 km road out and back, alloy wheels, then carbon with a disc. His laps: CdA −9.6%, or −10.6% against the mean of his two alloy rides. A Notio air sensor on the same bike and the same rides: −10.9%. Two alloy rides at 328 W and 359 W came out 2.2% apart, so power did not sway the method.

**Head up: seen.** Same rider, five blocks on one road, head up against his usual position. Without the air sensor: +8.2 to +9.4% CdA. With it: +8.5%. The Notio's own number: +8.4%. About 17 W at 43 km/h, or 1:24 over 40 km.

**Three helmets: not seen.** Two laps per helmet on a 3.2 km out and back, no air sensor. One helmet against another came out −1.9%, a third against the first −1.0%. Every gap sits inside its own ±2.6% error, and one helmet repeated against itself 5.9% apart. The test cannot name a winner.

The most useful miss was head down with a shrug. With the air sensor it read 2 to 4% faster, without it 1 to 2.5% slower: the same ride with opposite signs. Barry's tunnel calls that change small in drag terms, and a road test without a sensor cannot call it at all. Two methods disagreeing on a sign draws the line in the table above better than any argument.

## What cancels, and what does not

Worth checking before you trust any field number, ours included.

![What cancels in the difference between two setups: rolling resistance, mass, the power meter's scale, the wind and the elevation. In one absolute CdA none of them do](/media/academy/road-aero-test/cancels.webp)

**In a difference between two setups**, rolling resistance, mass and power-meter scale error cancel, as long as only the tested item changed. Wind gets solved: an out-and-back pair gives two equations for two unknowns, CdA and the wind along the road. Height comes from the barometer, averaged over every pass of the same stretch. On a calm morning the two directions can be added with the wind set to zero, and the height steps cancel on their own.

**In one setup's absolute CdA**, nothing cancels. Rolling resistance at ±0.001 is usually the biggest term, and more laps will not shrink it. After that: power meter ±2%, mass ±1 kg, and air density, which depends on whether you measured temperature and pressure or let a head unit in the sun guess. An absolute CdA from a road always arrives with a band around it.

![The band on one absolute CdA: rolling resistance at plus or minus 0.001 contributes 4.5%, guessed air density 2.7%, the power meter 2.4% and mass 0.3%, while the laps' own spread of 2.6% is the only part that shrinks when you ride more of them](/media/academy/road-aero-test/band.webp)

**Then there is you.** Nobody sits the same way twice. In our own trainer test the same head-up position, sat twice, gave frontal areas 15.8% and 13.7% above base: about 2 points of pure sitting noise before the air does anything. A tunnel answers that with a laser spot to aim your head at. On the road the front camera does the same job, because head height and width get measured in every block.

## Where it stops working

- A tunnel or a velodrome holds the air still. A road does not: a breeze of 0.5 m/s over half a lap moves CdA by about 5%.
- Above roughly 6% lap-to-lap spread the road was too noisy that day, and the honest output is no result.
- Most helmets and all clothing details stay unresolved without an air sensor.

## How to run one

![The protocol: one road out and back, A then B then A again, with the repeat of A as the day's honesty check](/media/academy/road-aero-test/protocol.webp)

- Out and back, or a short loop, no stops, early morning, wind under 2 m/s.
- A, B, A: the repeat of A tells you how noisy your road was that day. Ours came back within 2%.
- Same power on every lap. Same kit except the one thing you are testing.
- Laps per setup from the table above. A result inside the error means "too close to call".

[[widget:road-laps]]

## You can run this in Flapp

The test above is a feature. On a saved setup you upload the ride file from the test itself, Flapp finds the out-and-back laps in it, and you mark which were A and which were B. Back come the CdA of every lap, the difference between setups with its 95% band, and a verdict, "too close to call" included. A single setup gets its CdA with the full band from the section above, assumptions and all.

The ride file is never stored, because it carries a GPS track that usually starts at your front door. The test is still a pilot, open to named testers while we watch it on roads that are not ours.

It also feeds question 1. Every road pair is a check on the position estimate against the same rider's measured numbers, and the estimate moves when the road disagrees with it. The road referees this, and the model answers to it.

## What we still do not know

- **How a bundle splits.** Change clip-ons, position, helmet and wheels between two races and the total is measurable while the split is guesswork. One change at a time, or no claim.
- **Whether our lap counts travel.** The 2.6% per lap belongs to our roads. A rougher surface will be worse, and today we cannot tell a rider which theirs is before they ride it.
- **The floor under 2%.** Everything smaller needs an air sensor so far. Whether a tighter protocol can push that floor down is open, and the shrug test says lap count alone will not do it.
- **How far one rider's answer carries.** Both clean comparisons come from one rider on one bike. Underwood saw the sign of a bar change flip between riders, so we should expect the same.

These sit in the queue. The tests continue.

## Where you come in

If this reasoning breaks somewhere, we would rather hear it from a fitter or a rider with a power meter than find out in a year.

Two ways in. Run the A, B, A above on a change you want settled and send us the pair; we will analyse it and publish what it says, including a null result. If you already measure CdA, with an air sensor, in a tunnel or on a velodrome, a pair of your numbers against the same position on video is the most useful thing anyone can give us, because it tests question 1 head on. Write to support@getflapp.com.

## The bottom line

A power meter on a quiet road is no tunnel, and it is a long way from nothing. It caught a disc wheel and a raised head within 1.3 points of an air sensor, and it could not separate three helmets. Test what is worth its lap count, measure at the head, and when a result lands inside its error, say that out loud.

Full protocol and the physics: [Field CdA: one ride, one way, is a guess](/academy/field-cda).
