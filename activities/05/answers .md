# Ask, Verify, Teach: Deep RL 🤖 (Answers)

CSC173 · Intelligent Systems · Deep Reinforcement Learning · Activity 05 · Pairs

| | |
|---|---|
| Pair number | [__] |
| Partner 1 | Jazrel Xandrei Quinlob · 2023-3984 · AI tool: Claude |
| Partner 2 | Bobeth Jr. B. Maghuyop · 2023-0246· AI tool: Chatgpt |

---

## Warm-up, no AI

Each partner answered alone, then compared.

| | W1 | W2 (γ ≈) | W3 |
|---|---|---|---|
| Partner 1 | A reward: feedback telling it how good its action was, not the right answer. | About 0.84 | The longer path through the middle, because a 10% slip next to the cliff could drop the agent into it. |
| Partner 2 | The agent will recieve a reward, feedback for how good its answer | 0.8 | I would take the longer path in the middle to avoid the 10% slip |

---

## Station A. The RL problem (slides 3–8) · Partner 1

### Explore (no AI)

- A1. Slide 5, *Keep learning* (speed *fast*):

  | Question | Result |
  |---|---|
  | First reached the trophy | Episode 7 |
  | Reached the trophy in 10 of the last 10 | After 34 episodes |
  | Final route | 16 steps |

- A2. Slide 6, the whole loop until the episode ends:

  | t | State Sₜ | Action Aₜ | Reward Rₜ₊₁ |
  |---|---|---|---|
  | 0 | level start | Right | 0 |
  | 1 | enemy ahead | Jump | +1 |
  | 2 | coin above | Jump | +5 |
  | 3 | pipe ahead | Right | 0 |
  | 4 | flag in sight | Right | +10 |
  | 5 | episode ends | — | — |

  Total reward = 0 + 1 + 5 + 0 + 10 = 16

- A3. Slide 8, switch from *Feast later* to *Snack now* at γ ≈ 0.836 (where 2 = 10·γ⁹):

  | γ | G(snack) | G(feast) | Agent prefers |
  |---|---|---|---|
  | 0.8 | 2.00 | 10 × 0.134 = 1.34 | *Snack now* (short-sighted) |
  | 0.9 | 2.00 | 10 × 0.387 = 3.87 | *Feast later* (far-sighted) |

### Verify

| AI answer | Mark | Why |
|---|---|---|
| Prompt 1. Markov property + γ analogy | ✅ | Definition matches slide 7; γ analogy matches slide 8 (0.9 → feast, 0.8 → snack) |
| Prompt 2. G₀ with γ = 0.9 | ✅ | Checked on calculator: 0 + 0.9×1 + 0.81×5 + 0.729×0 + 0.6561×10 = 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511. R₅ uses γ⁴ (not γ⁵), matching slide 7’s formula |
| Own prompt. γ = 1 | ✅ | AI said with γ = 1 nothing is discounted, so G is the plain sum; in a never-ending task it can grow forever. Slide 7 allows γ ∈ [0,1]; with γ = 1 my A2 episode gives G₀ = 16, the same as the demo’s total reward |
| Slide 5 robot vs trial and error | ✅ | The robot started with no knowledge, hit dead ends (red dots) early, first reached the trophy at episode 7, and by episode 34 succeeded 10/10 on the 16-step shortest path. Slide 5 says it learns “only by trying and getting feedback.” |

### Summary

- The agent learns through trial and error: every mistake counts as feedback that helps it reach the goal.
- The agent’s interaction with the environment is made of state, action, reward and transition, repeated in a loop.
- γ decides how much later rewards count: a low γ makes the agent short-sighted (takes the snack now), a high γ makes it far-sighted (waits for the feast).

### Quiz question for Partner 2 *(answer at the bottom of this file)*

> In the agent–environment loop (slide 6), what is the only signal that guides the agent’s learning?

Answer: the reward (Rₜ₊₁)

---

## Station B. Agent components (slides 10–13) · Partner 2

### Explore (no AI)

- B1. Deterministic with 100 sample: all 100 choose right. stochastic with π(Right∣s₅) = 0.7 and sample 100 twice. 1st: right: 66, up: 34. 2nd: right 73, up 27
- B2. In 0.5 the sample is distributed with 0.5 probability while 1.0 all samples will choose right
- B3. The value in the cell right next to the trophy is -1, -7 on where the agent starts. A value of -8 means the cell is 8 steps away from the trophy, since every step costs -1, so a bigger negative number means farther away and not "wrong direction".

### Verify

| AI answer | Mark | Why |
|---|---|---|
| Prompt 1. V evaluates states, while Q evaluates actions within states; therefore, Q allows an agent to directly select the best action without explicitly knowing the environment's transition probabilities, provided its Q-values have already been learned. |✅ | Checked on slide 12. V gives one number for a state, Q gives one number for each action inside that state. If I already have Q I just pick the biggest one, I do not need to know the transition probabilities anymore. With only V I still need them to compute what each action would do. |
| Prompt 2.  70 Right actions and 30 Up actions |❌| It said exactly 70. Slide 11 says the policy samples, so it is about 70 and not exactly 70. My two B1 runs were 66 Right then 73 Right. So the answer should be around 70, not a fixed 70. |
| Own prompt.  A deterministic policy chooses Right all 100 times. A stochastic policy (70% Right, 30% Up) may produce different counts each time, such as 72 Right and 28 Up in the first sample, then 68 Right and 32 Up in the second. |✅ | Same as my B1 counts, the numbers change every sample because the action is picked from a probability. Slide 11 shows the arrows stay the same but the path changes each run. |

### Summary

- Vπ(s): Measures how good it is to be in a particular state based on expected future rewards.
- Qπ(s, a): Measures how good it is to take a specific action in a particular state.
- Deterministic policy: Always selects the same action, while a stochastic policy selects actions based on probabilities.

### Quiz question for Partner 1

> What is the main difference between a deterministic policy and a stochastic policy in reinforcement learning?

Answer: A deterministic policy always chooses the same action in a given state, while a stochastic policy chooses actions randomly according to assigned probabilities.


---

## Station C. Grid World by hand (slides 15–20) · Partner 1

### Explore (no AI)

- C1. Slide 16, Try 100 times:

  | Start | Action | Went as intended | Slipped | Average reward |
  |---|---|---|---|---|
  | s₈ | Right | 93 (to s₉) | 7 (4 → s₅, 3 → s₇) | 9.30 |
  | s₃ | Right | 94 (hit the wall, stayed in s₃) | 6 (3 → s₆, 3 → s₂) | −0.94 |

  Why the s₃ average is negative: s₃ is in the top-right corner, so moving Right hits the wall (reward −1, agent stays). 94 tries × (−1) + 6 slips × 0 = −94, and −94 ÷ 100 = −0.94.
- C2. Slide 18, action values for s₈ (all V = 0 except the goal reward):

  | Action | Terms (from the demo) | Q(s₈, a) |
  |---|---|---|
  | Right | 0.9×(10+0.9×0) s₉ + 0.05×(0+0.9×0) s₅ + 0.05×(0+0.9×0) s₇ | 9.00 |
  | Up | 0.9×(0+0.9×0) s₅ + 0.05×(0+0.9×0) s₇ + 0.05×(10+0.9×0) s₉ | 0.50 |
  | Left | 0.9×(0+0.9×0) s₇ + 0.05×(0+0.9×0) s₅ + 0.05×(10+0.9×0) s₉ | 0.50 |
  | Down | 0.9×(−1+0.9×0) wall + 0.033×(0+0.9×0) s₅ + 0.033×(0+0.9×0) s₇ + 0.033×(10+0.9×0) s₉ | −0.57 |
- C3. Slide 19, Run to convergence, γ = 0.9, slip 10%:

  | Setting | V(s₁) | V(s₅) | V(s₈) | V(s₃) | Arrow in s₃ |
  |---|---|---|---|---|---|
  | No cliff | 6.96 | 8.68 | 9.78 | 8.62 | ↓ Down |
  | s₆ is a cliff (−10) | 6.80 | 8.00 | 9.75 | 4.67 | ← Left |

  With no cliff, it converged after 15 sweeps (s₁ and s₅ show a Down/Right tie). With the cliff on, it converged after 17 sweeps. Clicking s₃ shows its four action values: Right 2.694 · Up 2.694 · Left 4.666 (best) · Down −8.370.

### Verify

| AI answer | Mark | Why |
|---|---|---|
| Prompt 1. Q(s₈, a) with the slip rule | ✅ | AI got Right 9.00 · Up 0.50 · Left 0.50 · Down ≈ −0.57, the same as my C2 values from slide 18. Slip split also matches the demo: 0.05 to each of two neighbours, 0.033 to each of three when Down hits the wall |
| Prompt 2. Why s₃ changes from Down to Left with the cliff | ✅ | Matches C3: the arrow in s₃ flipped ↓ → ←. With V(s₂) = 7.00 from the demo, AI’s formulas give Down = −9 + 0.09 × 7.00 = −8.37 and Left = 0.81 × 7.00 − 1 = 4.67, matching the demo’s Q(s₃, Down) = −8.370 and Q(s₃, Left) = 4.666 |
| Own prompt. Why slide 18 uses 0.0 for s₉’s future value | ✅ | AI said +10 is the reward for entering s₉, and s₉ is terminal so its future value is 0. Slide 18 shows 0.9 × (10 + 0.9 × 0.0) = 9.0, and slide 19 says a terminal square has V = 0 |

### Summary

- Actions in Grid World are uncertain: the agent moves where it intends 90% of the time and slips to a neighbouring square otherwise, so 100 tries from s₈ gave 93 successes, not 100.
- The agent scores each action by multiplying the chance of every possible outcome by its reward plus the discounted value of where it lands, then picks the action with the highest total, which is why Right (9.00) beat Down (−0.57) from s₈.
- When s₆ became a cliff, going Down from s₃ risked −10 most of the time, so the agent switched to Left and took a longer but safer path through the middle.

### Quiz question for Partner 2 *(answer at the bottom of this file)*

> In the Grid World (slide 16), what is the chance that an action goes where the agent intends, and what happens the rest of the time?

Answer: 90% it goes as intended; the other 10% it slips to a neighbouring square

---

## Station D. Going deep (slides 22–27) · Partner 2

### Explore (no AI)

- D1. Greedy policy: s₁ → Left · s₂ → Right · s₃ → tie (either) · s₄ → Left. the state 3 is the tie
- D2. Grid world 100×100: 10,000 states × 4 actions = 40,000 Q-values (156.3 KB as 32-bit floats).
Screen of 84×84 grey pixels (256 levels): 256^7056 = ≈ 10^16,992 possible states. 
- D3. The policy network outputs probabilities while the Value network outputs a value
- D4. PPO, DDPG and SAC

### Verify

| AI answer | Mark | Why |
|---|---|---|
| Prompt 1.  1. Why are value-based methods like DQN restricted to discrete actions?<br>DQN produces one Q-value for each possible action and chooses the action with the highest value. This works for a limited number of discrete actions, such as Left, Right, Up, and Down. For continuous actions, there are infinitely many possible values, making it difficult for DQN to calculate and compare every action.<br>2. What do experience replay and target networks do in DQN?- Experience Replay: Stores past experiences and randomly samples them during training. This allows DQN to reuse data and reduces dependence on consecutive experiences.<br>- Target Network: Uses a separate, slowly updated network to calculate target Q-values. This prevents targets from changing too quickly and makes training more stable.<br>3. Why does REINFORCE have high variance?<br>REINFORCE updates its policy using the total reward from an entire episode. Since rewards can vary significantly between episodes, the calculated updates can also vary greatly. This makes learning unstable and slower because the agent may need many episodes to learn a reliable policy. |✅ | Checked against the Key Advantage and Key Disadvantage columns on slide 26 and it says the same thing. DQN needs one Q value per action so it needs discrete actions. Replay reuses old experiences. The target network keeps the target from jumping around. REINFORCE is noisy because it waits for the whole episode before it updates. |
| Prompt 2.  An 84×84 image has 7,056 pixels, and each pixel has 256 possible levels. Therefore, the total number of images is \(256^{7056}\). Converting this to a power of 10 gives approximately \(10^{17,001}\) different images. |❌ | It said \(10^{17,001}\). The real one is \(256^{7056}\), and 7056 × log10(256) = 7056 × 2.4082 = 16,992.5, so it is about \(10^{16,992}\) or 3.5 × 10^16,992. Slide 23 gives the same number I wrote in D2. So the AI is about 8 powers of 10 too high. |
| Own prompt. I would choose DDPG (Actor-Critic) because a robot arm needs continuous movements, such as adjusting its position and direction smoothly. DDPG can handle continuous actions and uses experience replay and target networks to make training more stable.    |✅ | Slide 27 puts DDPG under continuous control and it says it is for smooth continuous actions, so a robot arm fits. It also keeps the replay and target network from DQN, same as I wrote in D3. |

### Summary

- Value-based methods like DQN work best with discrete actions because they calculate Q-values for each possible action.
- DQN uses experience replay to reuse past experiences and target networks to stabilize training.
- REINFORCE has high variance because it updates the policy using total episode rewards, which can vary greatly.
- DDPG is suitable for robot arms because it handles continuous actions and supports smooth movements.

### Quiz question for Partner 1

> Which algorithm would you choose to teach a robot arm to reach for a cup, and why?

Answer: I would choose DDPG because it handles continuous actions, allowing the robot arm to make smooth and precise movements when reaching for a cup.

---

## Teach-backs

| Station | Claim the listener checked | Slide | ✅ / ❌ | Listener | Quiz answer correct? |
|---|---|---|---|---|---|
| A | γ near 1 makes the agent far-sighted; the switch to the snack happens at γ ≈ 0.836 | 8 | ✅ | BM | Yes |
| B | Deterministic policy: π(s)=a picks the same action for a state<br>Given state s, the policy always chooses the same action a<br>Stochastic policy: π(a∣s)=P(At = a ∣ St = s)<br>Policy outputs a probability distribution over actions, not a single action | 10 | ✅| JXQ | Yes |
| C | From s₈, Right goes as intended about 90% of the time and slips otherwise | 16 | ✅ | BM | Yes |
| D | DDPG. Applied the DQN stability mechanisms (Experience Replay, Target Networks) to the Actor-Critic framework, enabling off-policy learning for continuous control. | 27 | ✅| JXQ | Yes |

## Catch the AI

| Your prompt | What the AI said | Why it’s wrong (slide + numbers) |
|---|---|---|
| How many different 84×84 grayscale images are there if each pixel has 256 levels? Give the answer as a power of 10 and show how you got it. | 256^7056, so about \(10^{17,001}\) different images. | It got the base right but the exponent wrong. 84 × 84 = 7,056 pixels, so the count is 256^7056. log10 of that is 7056 × log10(256) = 7056 × 2.40824 = 16,992.5, so the answer is about \(10^{16,992}\), or 3.5 × 10^16,992. Slide 23 gives the same 10^16,992 I wrote in D2. The AI is about 8.5 powers of 10 too high, which is more than a billion times off. |

## Exit ticket, alone, no AI

| | E1 | E2 | E3 | E4 |
|---|---|---|---|---|
| Partner 1 | State, action, reward and transition (next state). The reward is the only learning signal. | 10 × 0.9³ = 10 × 0.729 = 7.29, which is less than 8, so +8 now is worth more. | Walking past the cliff risks slipping into it for −10, so the safer route has a higher expected value even though it is longer. | Pixel screens have far too many possible states to store in a table, so a neural network approximates Q (or the policy) and generalizes across similar states. |
| Partner 2 | The four are the state, the action, the reward and the next state. The reward is the only one it learns from, because it is the only thing that tells the agent if what it did was good or bad. | 10 × 0.9³ = 10 × 0.729 = 7.29. That is less than 8, so the +8 right now is worth more and I take the +8 now. | Going near the cliff it can slip into it and lose −10, so the longer way has a higher expected value even if it takes more steps. | An Atari screen has too many states for a table, 84×84 pixels with 256 levels is already about 10^16,992. So a neural network replaces the table, it guesses the Q value for a state instead of looking it up. |

---

## Quiz answers

| Station | Answer |
|---|---|
| A | The reward (Rₜ₊₁), slide 6 |
| B | A deterministic policy always chooses the same action in a given state, while a stochastic policy chooses actions randomly according to assigned probabilities. |
| C | 90% as intended; the other 10% the agent slips to a neighbouring square (slide 16) |
| D |  I would choose DDPG because it handles continuous actions, allowing the robot arm to make smooth and precise movements when reaching for a cup. |