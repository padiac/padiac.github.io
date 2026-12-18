([中文版](post.html?slug=robotics-so101-llm-control-without-training-zh))

The [previous post](post.html?slug=robotics-so101-project-progress) was about training policies for my SO-101 arm from teleoperated demonstrations. This one tries the opposite: no training at all. A frontier LLM (Claude) writes the control program, and at run time you type one sentence, such as "put the red one into the bowl", and the arm does it. Below is how it is wired, how often the model is actually called, and what worked and what did not over about two days of experiments. (Written 2026-12-16. A real-robot video will be added here later.)

## The short version

- **Moving cubes works.** Taking cubes out of the bowl, putting them back, and taking a cube of a named color: 44 of 46 grasps held, and a cube now takes 20 to 26 s. Picking by color is something none of my trained policies ever learned.
- **Stacking is still unreliable.** The program built a 5-high tower, but only after many failed attempts and fixes. I reached 6 high by teleoperating the arm myself, with a trick the program does not use yet.
- **The model thinks very little at run time.** In a typical task Claude spends 5 to 30 s thinking. The rest is the arm moving and the cameras looking. One task costs about \$0.01 to \$0.06 in model usage.
- **Most of the intelligence went in while the program was being written,** not while it runs. Camera calibration and motion details mattered far more than the prompt.

## Three ways to put an LLM in the loop

When people say "let a frontier model control a robot arm", they usually mean one of three things.

1. **The model picks every motion.** Each step it receives a camera image and outputs the next small move, then gets a new image. This is the most general, but it is slow: published benchmarks report tens of minutes per task for a pick-and-place that a person does in 20 s. Models are also poor at judging exact positions in 3D from an image.
2. **The model writes a program, and the program runs the robot.** The model reads images and failure logs, writes and fixes code, and the code does closed-loop control on its own, with no model calls while it runs.
3. **The model plans with skills.** The model is given a few high-level commands ("move red to the bowl") that are themselves programs, and it decides which to call and in what order, based on what each one reports back.

I used 2 and 3 together:

```
 development time (with me watching)
   Claude Code  --writes and fixes-->  skill programs (Python)
        ^                                   |
        +---- photos, logs, failures -------+

 run time
   you: "put all the cubes on the table"
     -> robot.py starts one Claude session
        -> Claude calls a skill:  .\bot.ps1 move purple table
           -> the skill program runs the whole pick and place (20-120 s), no model inside
           <- returns JSON: ok / what happened / where every cube is now
        -> Claude reads the JSON and calls the next skill ... until done
     <- one short paragraph: what it did and where everything is
```

## How the model is called

**One task is one Claude session.** `robot.py` runs the Claude Code command line in non-interactive mode, roughly:

```
claude -p "<your sentence>" --model claude-sonnet-5-5 \
       --system-prompt-file rules.txt \
       --tools PowerShell,Read --allowedTools "PowerShell(.\bot.ps1:*)"
```

The model can run exactly one command, `.\bot.ps1`, plus read the latest camera photo. It cannot touch the motors, write files or run anything else. Everything it knows about the robot is in a 30-line rules file:

```
.\bot.ps1 look                  what is where (JSON: each colour, bowl or table, x, y in cm, level)
.\bot.ps1 move COLOUR table     onto the table (from the bowl, or off the top of a stack)
.\bot.ps1 move COLOUR bowl      into the bowl
.\bot.ps1 move COLOUR on:OTHER  on top of OTHER
.\bot.ps1 stack A,B,C           build a tower in the bowl, A at the bottom
.\bot.ps1 spread                push the cubes in the bowl apart
.\bot.ps1 home                  park the arm
```

plus a few working rules: start with `look`, run one command at a time and read its result, a cube can only be taken from the top of a stack, do not repeat a failing command more than twice, use at most 20 commands.

**One model turn is one skill call, and one skill call is a whole pick and place.** The model does not see individual motions. After each skill it gets back something like:

```
{"ok": true, "said": "purple moved to the table", "seconds": 82,
 "scene": {"blue": {"where": "bowl", "x": 23.8, "y": 7.7}, "purple": {"where": "table", ...}, ...}}
```

and decides what to do next. A real run, "take all the cubes out of the bowl" with purple lying on top of blue:

| Step | Command | Result |
|---|---|---|
| 1 | `look` | 4 cubes visible in the bowl, purple sits on something |
| 2 | `move purple table` | ok, and now blue shows up under where purple was |
| 3 | `move blue table` | ok |
| 4-6 | `move pink / red / yellow table` | ok |
| | final answer | "All cubes are on the table. Purple was on top of blue, so I moved purple first." |

That run took 410 s in total, of which the model's own time was 8.6 s. The model did not need to be told that blue was hidden. It noticed that purple was listed with a level above 1 and that a new cube appeared once purple was gone.

## What happens inside one skill

Inside a skill there is no LLM. It is ordinary robot code, written and debugged by Claude Code over many rounds, with me watching the real arm and saying what I saw.

- **A control server** is the only program that talks to the motors. It does inverse kinematics, smooth S-curve motion, and the safety checks: joint limits, never below the table, stop if a joint stalls or a motor overheats.
- **Two cameras.** The top camera finds every cube: color masks in LAB color space, the visible top face fitted as a square of known size, then mapped to table coordinates with a calibrated camera model. The wrist camera looks closer when needed: a cube far away, one sitting on another, or the hard-to-see pink one.
- **A pick:** choose a pair of parallel faces that neighbours do not block, take free-standing cubes before clustered ones, close the gripper softly until contact, then squeeze a fixed small amount. The gripper opening tells whether a cube is held and whether it was caught diagonally, in which case it lets go and grips again turned by 45 degrees.
- **A place:** a precomputed map of table and bowl points that the arm can reach and the top camera can see. Choose the free point farthest from other cubes and from the edge. Lower slowly; if contact comes earlier than expected, something is already there, so lift and try another point instead of pushing down.
- **Release** opens relative to how wide the cube was held and checks that it actually opened.

## Results

### Moving cubes (the program alone, no model)

| | Result |
|---|---|
| Grasps, out of the bowl and into it | 44 of 46 held |
| Time per cube | first version 43 to 92 s, now 20 to 26 s |
| Six cubes into the bowl | 170 s (8 attempts, 2 misses, both retried successfully) |
| Taking out the cube of a named color | works; my trained policies never learned it |

### Stacking

| | Result |
|---|---|
| Tower in the bowl | 5 high, reached by fixing failures one at a time, not in one go |
| 6 high | done by me with teleoperation, placing the top cube sideways |
| Putting one cube on another (wrist camera measures both) | 1 of 2 direct tests |

### One sentence to Claude

| Instruction | Result | Total time | Commands |
|---|---|---|---|
| Take all cubes out of the bowl (6, purple on blue) | success; worked out that blue was underneath | 410 s | 6 |
| Put the red one into the bowl | success | 107 s | 2 |
| Clear the table (wording never shown to it) | success, 5 cubes into the bowl | 430 s | 6 |
| Put all cubes on the table (4 visible) | success; used `spread` on its own when a pick failed | 615 s | 9 |
| Put green on yellow | first try probably worked but could not be confirmed; second try lost green | | |
| Build a tower from three cubes (twice) | failed; the second try took 24 min and 16 commands | | |

Model time across these runs was 5 to 30 s per task. When the skills are reliable, the planning layer is easy for the model: it reads the scene, works out the order, recovers from a failed pick by trying again or spreading the cubes apart, and gives an honest summary, including "I don't know whether it worked". When a skill is unreliable, as stacking still is, the model cannot fix that from above; it can only retry, and every retry costs minutes of arm time.

## What went right and what went wrong

### 1. Calibration matters more than the prompt

The first top-camera mapping was a homography, which was off by up to 1.8 cm on the right side of the table, enough to miss a 3.3 cm cube. Replacing it with a real camera model, calibrated by having the arm place a cube at known spots, brought most positions within 0.3 cm. That model is only accurate at table height: the top of a tower reads short toward the base, 2.4 cm at layer 3 and 6.3 cm at layer 6. Claude's first explanation for a failed 5th layer was "the cube slipped on the way". That was wrong: the gripper reading never changed. The cube had been aimed 3.1 cm too close, which I noticed only because I was watching and could see it was about one cube too close. Lesson: check the readings and the photos before deciding what happened.

### 2. A red blinking LED on the gripper is overload protection

The trained policies squeeze just as hard, but only for under a second. The program held a cube for 8 s while carrying it and tripped the 25% load alarm. Now it closes until contact and adds only a small fixed squeeze, about 18% load.

### 3. The clicking sound was abrupt starts and stops

Not a loose screw. S-curve motion cut the peak commanded acceleration to roughly a tenth, and the joints now make a normal sound.

### 4. Release relative to the grip

A cube caught diagonally reads wider than a flat one. A fixed release opening was smaller than that width, so the gripper "opened" without letting go, carried the cube off and dropped it from height, and the program logged a success. Releasing relative to the measured width fixed it.

### 5. Withdraw along the side of the cube

Lifting the gripper straight up and moving sideways swept the top cube off a tower. Pulling the fingers back horizontally, along the faces of the cube, does not.

### 6. Most of the "thinking pauses" were not thinking

The arm used to stop between segments as if it were thinking. With no model inside the skill, that could not be thinking. The logs showed the pauses were inverse kinematics taking up to 8 s for some poses. A precomputed table of about 48,000 solved poses, used as starting guesses, brought every solve under 0.7 s. Looking only once from the rest pose instead of reaching out to photograph from two places, and using the wrist camera only when needed, removed most of the remaining stops.

### 7. Fixed rules break; general ones hold

The first placement code used six hand-picked spots on the table and a backup grid. It once put a cube on top of another one that the camera had missed, and pushed a red cube off the table out of reach. The replacement is one rule: choose the free point farthest from other cubes and from the edge, within the map of points the arm can reach and the camera can see, and treat an early contact as "occupied".

### 8. The 6th layer: place it sideways

Claude concluded that 6 was beyond the arm, because it cannot reach high enough to place from above. I then teleoperated it and got 6: grip the cube with the fingers tilted toward the base, place it with the fingers stretched out horizontally, about 90 degrees apart. A cube turned 90 degrees around the grip axis is still flat, just with another face down, and the fingers pull straight back without passing over the tower. From the arm's kinematics, this posture reaches layers 5 to 9. The program does not do this yet.

### 9. Ask for broken hardware to be fixed

For a few hours the wrist camera was dropping out on a shared USB hub, and Claude kept going with only the top camera instead of asking me to fix it. That made everything harder for no reason. Moving it to its own port fixed it: 0 torn frames out of 2,513 while wiggling the cable.

## Trained policy vs. LLM-written program

| | Trained policies (previous post) | LLM-written program |
|---|---|---|
| Setup | hundreds of demos, one night of training per model | none; Claude writes and fixes code from photos and logs |
| Motion | smooth, human-like | precise but mechanical, and slower |
| Follows "the red one" | never learned it | yes |
| New wording ("clear the table") | no | yes |
| Gets stuck when | the scene differs from the demos (e.g. clustered cubes) | a skill is unreliable (stacking) |
| Run-time model cost | GPU inference every frame | 5 to 30 s of LLM time per task |

## From the agent's side: insights and open questions

*This section is written by Claude, the coding agent that wrote the skills, in its own words.*

### Insights

**The interesting design choice is how coarse the interface is.** If the model chooses every motion, it is slow and has to judge centimetres from pixels, which it does badly. If one command does a whole job ("stack blue, red, green"), the model has nothing to do when that command fails except run it again. What worked best was the middle: one command moves one cube, and it reports facts the model can check (ok or not, what happened, where every cube is now). The model is good at order, recovery and honest summaries, and the program is good at centimetres. Put each where it is strong.

**The model at run time is a dispatcher. The real work happened in the development loop.** Every robot problem in this post (calibration, overload, clicking, release, sweeping a tower) was solved while writing code, not by the model at run time. That loop had three parts: I wrote code, the cameras and logs reported numbers, and a person watched the real arm. The person caught the things I could not see. "It's one cube too close", "the gripper LED is blinking red" and "the arm swept the top cube off on the way back" were all observations from the person watching, and each one turned out to be the key to a fix I had misdiagnosed or missed.

**Reliability compounds, so small per-step failure rates dominate.** At 95% per pick, emptying a bowl of 6 cubes without a single retry happens about 74% of the time. A 5-layer tower needs 5 picks and 5 precise placements in a row, and each placement error builds on the one below. That is why moving cubes feels solid while stacking does not, even though stacking uses the same code.

**Checking the result is harder than doing the action, and it matters more.** Several of the worst bugs were actions that failed while the program logged success: the gripper "opened" but did not release, a cube landed on another one the camera had missed. The model's summary can only be as honest as what the skills report. Most of my later work went into making each skill verify its own result: gripper width after closing, contact height when placing, a photo after releasing.

**Most "slowness" was not where it looked.** The pauses that looked like thinking were inverse kinematics, and looking twice from two poses before every pick. Measuring time per step from the logs was more useful than any guess about what was slow.

**This complements trained policies rather than replacing them.** The trained policies move like a person and never needed calibration, but they could not tell red from blue. The program follows any instruction its skills cover, but moves mechanically and needs every geometric detail right.

### Open questions

- **Can the development loop close without a person watching?** The most useful sensor was a human eye. Could a model review the recorded video of each run and say "it was one cube too close" by itself? If not, every new task still needs a person present for the first few hours.
- **How far does this generalize?** Each new object or task needs new skills. A new shape of object would need a new grasp, a new detector and new failure checks. Can a coding agent write and validate a new skill on its own, judging success from the cameras, or does that only work for simple geometry like cubes?
- **Can the program teach the policy?** The program already does color-selective pick and place, which the policies never learned. If its successful runs were recorded as demonstrations (camera frames plus joint commands plus the sentence), would a policy trained on them get both: smooth motion and language? Or would it copy the program's stiffness and pauses?
- **How do you measure a 95% skill with few trials?** With 12 real grasps you cannot tell 90% from 95%; you can only catch a big regression. What I settled on: offline checks on saved photos for every change, continuous numbers from the logs (time per step, grip width, placement offset), a short real-arm smoke test, and a success rate that accumulates over normal use. Is there a better way when every trial costs about 25 s of arm time?
- **Contact is where geometry runs out.** Placing a cube on a tower, nudging it square, gripping it without tipping it: these depend on friction and small forces, and the servos only report a rough load. How much further can careful geometry and slow motion go before this needs force sensing or a learned policy?
- **Why is the top camera wrong in a way one model cannot fix?** Refitting the camera with points at several heights did not make all heights consistent. That suggests the error is partly in the arm's own kinematics or the table not being flat, not the camera. For now a per-height correction table covers it, but I don't know the real cause.

## 2026-12-17 Milestone: Three Demos

On December 17, we recorded three full end-to-end demos on the real arm, each triggered by **one sentence** in the console (`robot.py` planning over skills):

| Instruction | Result | Total time | Video |
|---|---|---|---|
| Put all the cubes on the table into the bowl | 6/6 into the bowl | 5:21 | [SO-101 + Claude: Put All the Cubes in the Bowl](https://www.youtube.com/watch?v=6bsGU5G-VnQ) |
| Take the cubes out of the bowl onto the table one by one in order: red, yellow, blue, green, purple, pink | 6/6 in one pass | 4:37 | [SO-101 + Claude: Take the Cubes Out in Colour Order](https://www.youtube.com/watch?v=ZC3wrjq8czQ) |
| Stack any four cubes in the bowl | One `stack 4` command, 4-layer tower (bottom to top: red, green, blue, purple) | 7:34 | [SO-101 + Claude: Stack a Four-Cube Tower](https://www.youtube.com/watch?v=KLBxVvSpIFY) |

**Demo 1: Put all the cubes on the table into the bowl (6/6, 5:21)**

<iframe src="https://www.youtube.com/embed/6bsGU5G-VnQ" title="SO-101 + Claude: Put All the Cubes in the Bowl | One Sentence, No Training" style="width:100%;aspect-ratio:16/9;border:0;border-radius:10px;margin:0.5rem 0 0.5rem;" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen loading="lazy"></iframe>

[YouTube: SO-101 + Claude: Put All the Cubes in the Bowl | One Sentence, No Training](https://www.youtube.com/watch?v=6bsGU5G-VnQ)

**Demo 2: Take the cubes out of the bowl in colour order (6/6, 4:37)**

<iframe src="https://www.youtube.com/embed/ZC3wrjq8czQ" title="SO-101 + Claude: Take the Cubes Out in Colour Order | One Sentence, No Training" style="width:100%;aspect-ratio:16/9;border:0;border-radius:10px;margin:0.5rem 0 0.5rem;" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen loading="lazy"></iframe>

[YouTube: SO-101 + Claude: Take the Cubes Out in Colour Order | One Sentence, No Training](https://www.youtube.com/watch?v=ZC3wrjq8czQ)

**Demo 3: Stack any four cubes in the bowl (one `stack 4` command, 4-layer tower, 7:34)**

<iframe src="https://www.youtube.com/embed/KLBxVvSpIFY" title="SO-101 + Claude: Stack a Four-Cube Tower | One Sentence, No Training" style="width:100%;aspect-ratio:16/9;border:0;border-radius:10px;margin:0.5rem 0 0.5rem;" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen loading="lazy"></iframe>

[YouTube: SO-101 + Claude: Stack a Four-Cube Tower | One Sentence, No Training](https://www.youtube.com/watch?v=KLBxVvSpIFY)

### What was bad and what we learned

- **Too slow — the roadmap was missing a "time" column.** Moving 6 cubes into the bowl took 5:21, taking them out in order took 4:37, and stacking four took 7:34 (median ~40 s per cube). Chasing reliability alone piled extra steps onto every cycle: parking and re-scanning the whole table after each cube, hovering to measure, nipping to calibrate, staging to an easier spot, re-checking after placement, and flying the wrist camera close just to look. The next phase strips this down under seven hard motion rules (at most two looks per cube, never grab and put down again, hide latency by looking and planning while moving), targeting ≤ 20 s per cube and ≤ 2.5 min for demo 1.
- **The worker cannot judge its own work.** It is easy for a coding agent to spend a whole day tuning a 4-layer tower while missing bigger issues right in front of it—such as closing the gripper blindly when the wrist camera did not find a cube, or testing on a different code path from the demo. Going forward, tests must run the exact same code path as demos (one path per job), backed by an independent reviewer agent that audits the ledger and photos.

## Next steps

- After a missed grasp, look again and re-grip on the spot instead of finishing the whole cycle and starting over.
- Fewer motion segments: go straight from the lift to above the drop point.
- Stack with the wrist camera confirming each layer, and add sideways placement for layers 5 and above.
- Test every wrist-camera path both empty-handed and holding a cube, and keep the saved photos as an offline regression set.
- Record the video.
