Since late August 2026 I have been training policies for an SO-101 robot arm with Hugging Face LeRobot, using demonstrations I recorded myself by teleoperation. Two tasks work well so far: putting a cube into a bowl, and taking all 6 cubes out of a bowl. Below are two real-robot videos and the main lessons from the past few months. (Updated 2026-12-04)

## Videos

### Taking all 6 cubes out of the bowl

<iframe src="https://www.youtube.com/embed/v5nwJXEzKRM" title="SO-101 multi block test" style="width:100%;aspect-ratio:16/9;border:0;border-radius:10px;margin:0.5rem 0 0.5rem;" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen loading="lazy"></iframe>

[YouTube: Lerobot SO-101 multi block test](https://www.youtube.com/watch?v=v5nwJXEzKRM)

The policy runs on its own, with no human intervention. In under 3 minutes it moves the 6 cubes onto the table one by one, and once the bowl is empty it returns to the rest pose and stops. This is the multi-task Diffusion Policy trained on the most data: 771 demonstrations across three tasks, with a task ID as input.

### Putting a cube into the bowl

<iframe src="https://www.youtube.com/embed/unm050S0jWs" title="SO-101 single block test" style="width:100%;aspect-ratio:16/9;border:0;border-radius:10px;margin:0.5rem 0 0.5rem;" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen loading="lazy"></iframe>

[YouTube: Lerobot SO-101 single block test](https://www.youtube.com/watch?v=unm050S0jWs)

The first task that worked: a yellow cube is placed at different spots on the table, and the arm picks it up and drops it into the black bowl. Trained on 130 demonstrations.

## Hardware and pipeline

- **Arms**: a pair of SO-101 arms. I move the leader arm by hand and the follower copies it. During recording a person drives the leader; at deployment the policy drives the follower directly.
- **Cameras**: two, one looking down from above the table and one on the wrist, at 30 fps.
- **Pipeline**: record teleoperated demonstrations → trim the still segments at the start and end → train in WSL on a single consumer GPU (usually 100k steps, one night) → deploy on the real robot from Windows.
- **Tooling around it**: before every run the arm is homed to the same start pose as in the demonstrations; every real-robot run is recorded for frame-by-frame analysis afterwards; every long training job has scheduled checkpoints so it can be resumed if it dies.

## Tasks and data

| Task | Demos | Notes |
|---|---|---|
| Put one cube into the bowl | 130 | yellow cube at varied positions |
| Take out the cube of a given color | 453 | 6 cubes of different colors in the bowl; the instruction names the color |
| Take all cubes out of the bowl | ~200 | 6 cubes one by one; later added "push apart, then grasp" and partly finished starts |
| All three tasks combined | 771 | every frame carries a one-hot task ID so the policy knows which task to do |

## Policies tried

- **ACT**: crisp and reliable, but a bit stiff. It has no language input at all, so it only ever does the one task in its training data.
- **Diffusion Policy**: the smoothest. Measured offline on the same real camera frames, action roughness is 0.106 for the demonstrations themselves, 0.143 for Diffusion Policy, 0.469 for ACT and 1.06 for SmolVLA. The ranking matches how they feel on the real robot.
- **SmolVLA**: follows language instructions, but its motion is off-target, slow and jagged.

The later tasks mostly use Diffusion Policy.

## Lessons

### 1. Trim the still segment at the start of each demo

Without trimming, the policy does not move at all from the start pose. In the first seconds of each demonstration the arm is still, so the label there is "keep waiting". At deployment the arm sits at the start pose and sees exactly that kind of frame, so it plans to wait. Waiting does not change the image, so the next plan is to wait again. It locks itself in place, and this holds for any policy that only looks at the current frame.

### 2. More data is not always better

For emptying the bowl, trained as a single task, the 100-demo model was the best. At 130 and 192 demos it became more hesitant and less precise. The new demos included "push apart, then grasp" and starts with only one or two cubes left in the bowl, while every demonstration ends with "bowl empty, arm back at rest, stop". With one or two cubes left, the scene looks a lot like that ending, and the policy cannot tell "one left, keep going" from "none left, stop".

After combining the three tasks and adding a task ID, the run in the video emptied the bowl completely. It is a single success, though; more runs are needed before drawing conclusions.

### 3. Cube layout matters more than the choice of model

The same model takes out several cubes in a row when the cubes are spread out in the bowl. When the 6 cubes are clustered together, every model barely moves. Clustered starts are rare in the training data.

### 4. Color instructions were not learned

For instructions like "take out the red cube", the policy mostly ignores the color and takes whichever cube is in front. One reason is that in these recordings the color word carries little information: the demonstrator tends to take the easiest cube, and the policy learns that habit. The other is that "same shape, different color" is a known hard case for this kind of model.

### 5. Deployment details matter just as much

- By default Diffusion Policy runs 100 denoising steps per plan, about 1 second, so the arm pauses each time it replans. The first step of a new plan also does not line up with the last step of the old one, so the base can jump by a few degrees. Switching to 10-step DDIM made each plan 10x faster, but with the shorter execution chunk the whole motion became stop-and-go, so I went back to the defaults.
- When deploying SmolVLA with real-time chunking, the blending window was set shorter than the actual latency. Blending stopped working, the arm lunged, the elbow stalled, the power supply tripped on overcurrent, and one power adapter died. The minimum blending window has since been raised.

## Next steps

- Compared with models from large labs, the main gap is pretraining data: I have a few hours of demonstrations and train from scratch. The plan is to try LoRA fine-tuning of a large pretrained model such as GR00T N1.7.
- Record extra demonstrations in exactly the scenes where the policy gets stuck, and add successful real-robot runs back into the training set.
- Use a reasoning model for high-level decisions: from the top camera it picks which cube to take next and judges whether the bowl is empty. When cubes are clustered it calls a scripted "spread them out" motion written with inverse kinematics, and Diffusion Policy only does the short "grasp one cube and take it out" motion.
