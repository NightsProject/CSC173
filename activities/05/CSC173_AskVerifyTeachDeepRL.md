# Ask, Verify, Teach: Deep RL 🤖 (In-Class Pair Activity)

**CSC173 · Intelligent Systems · Deep Reinforcement Learning · 60 minutes · Pairs**

| | |
|---|---|
| **Base material** | The whole *Deep Reinforcement Learning* deck (29 slides, with its interactive demos): **[Deep Reinforcement Learning deck](https://jjmmontemayor.github.io/csc173-1s-2026/lecture/CSC173-Deep-Reinforcement-Learning)** |
| **AI tool** | Any chatbot you already use (ChatGPT, Gemini, Claude, Copilot, …). **Each partner uses their own chat.** |
| **Mode** | Pairs, in class. 41 students → **19 pairs and one group of 3**. **Each partner** commits the pair’s answers to **their own** repository, and both copies must match. |
| **Submit on Moodle** | Repository URL and commit hash, **each partner submits** by the end of class |

## The idea

The deck is your **source of truth**, and the AI is your **tutor**. The deck is split into four **stations**. Each partner becomes the expert on two of them by exploring the demos, questioning the AI, and checking every AI answer against the slides. Then you **teach your station to your partner**, and your partner checks you. Nobody gets credit for checking their own work.

AI tutors are fast and patient, but they make mistakes with indexes, exponents and probabilities, and they don’t know how *our* demos are set up. Catching those mistakes is part of your grade.

## The four stations

| Station | Slides | Big ideas | Owner |
|---|---|---|---|
| **A. The RL problem** | 3–8 | Agent, environment, state, action, reward; trial and error; Markov property; return Gₜ; discount factor γ | Partner 1, round 1 |
| **B. Agent components** | 10–13 | Deterministic and stochastic policies; V and Q value functions; model-based vs model-free | Partner 2, round 1 |
| **C. Grid World by hand** | 15–20 | Slip (stochastic transitions); Bellman equation; value iteration; optimal policy π* | Partner 1, round 2 |
| **D. Going deep** | 22–27 | Q-tables and why they break; policy and value networks (actor and critic); DQN, REINFORCE, PPO, DDPG, SAC | Partner 2, round 2 |

**Group of 3:** Partners 1 and 2 own the stations as above. **Partner 3 is the Checker:** during each round, the Checker verifies the other two partners’ AI answers on the slides and initials them. During the teach-backs, the Checker asks the quiz questions and keeps time.

## AI ground rules

- Paste **slide text** into the chat, and describe the demo setup when it matters (for example, “slip is 10%, shared equally among the other neighbouring squares”). No personal information.
- Keep an **AI log** (one per partner): each prompt, a 1 to 2 line summary of the answer, and a mark: ✅ verified, ❌ wrong, ❓ couldn’t check.
- The warm-up and the exit ticket are done **without** the AI.

## The 60 minutes

| Clock | Part | What happens |
|---|---|---|
| 0:00–0:04 | Warm-up, no AI | Both partners answer 3 quick predictions alone, then compare. |
| 0:04–0:20 | Round 1, split | Partner 1 works Station A, Partner 2 works Station B, each with their own AI chat. |
| 0:20–0:27 | Teach-back 1 | Each partner teaches their station in 3 minutes. The listener checks one claim on the slides and answers the quiz question. |
| 0:27–0:43 | Round 2, split | Partner 1 works Station C, Partner 2 works Station D. |
| 0:43–0:50 | Teach-back 2 | Same as teach-back 1. |
| 0:50–0:56 | Catch the AI, together | Write one prompt that makes the AI get something about the deck wrong, and prove it with a demo. |
| 0:56–1:00 | Exit ticket, alone, no AI | Each partner answers four questions on their own. |

If one partner finishes a station early, they may start writing the teach-back. Don’t help with your partner’s station during a round. That’s what the teach-back is for.

## Every station has the same five steps

1. **Explore (no AI).** Use the demos on the station’s slides and record the numbers asked for.
2. **Ask.** Use the two given prompts, then **one prompt of your own**.
3. **Verify.** For every AI answer that can be checked, check it on the slides or with a calculator, and mark it in your log.
4. **Summarize.** Write the station’s big idea in **3 bullets, in your own words**.
5. **Quiz.** Write **one question** for your partner whose answer they can check on a slide, and write the answer on the back of your sheet.

---

## Warm-up, no AI (4 min)

Each partner answers alone, then compare.

**W1.** In supervised learning someone gives you the right answer. What does a reinforcement learning agent get instead?

**W2.** An agent can get +2 now or +10 nine steps later. Guess the discount factor γ at which it stops waiting for the +10: γ ≈ ____

**W3.** In a 3×3 grid where every move has a 10% chance to slip, would you rather walk next to a cliff or take a longer path through the middle? Why?

---

## Station A. The RL problem (slides 3–8)

**Explore (no AI)**

- **A1.** Slide 5: press *Keep learning* (speed *fast*). At which episode did the robot **first** reach the trophy? After how many episodes did it reach the trophy in **10 of the last 10**? How many steps does its final route take?
- **A2.** Slide 6: step through the whole loop until the episode ends. Copy the trajectory (S₀, A₀, R₁, S₁, …) and the total reward.
- **A3.** Slide 8: find the γ where the agent switches from *Feast later* to *Snack now*. Record G(snack) and G(feast) at γ = 0.8 and γ = 0.9.

**Ask**

> I am a computer science student. Here is a slide from my lecture: “[paste slide 7 text]”. Explain the Markov property with one example where it holds and one where it does not. Then explain the discount factor γ using one everyday analogy. Keep it under 200 words.

> On my slide 6 the rewards in one episode were R₁ = 0, R₂ = +1, R₃ = +5, R₄ = 0, R₅ = +10. Compute the return G₀ with γ = 0.9 using Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + ⋯. Show every term.

Your own prompt: for example, ask why the reward for action Aₜ is written **Rₜ₊₁** and not Rₜ.

**Verify:** check the G₀ calculation term by term with a calculator. Check the γ analogy against slide 8. Is the slide 5 robot’s behaviour consistent with what the AI said about trial and error?

---

## Station B. Agent components (slides 10–13)

**Explore (no AI)**

- **B1.** Slide 11: with the **deterministic** policy, sample 100 actions. Then switch to **stochastic** with π(Right∣s₅) = 0.7 and sample 100 **twice**. Record the counts each time.
- **B2.** Slide 11: set π(Right∣s₅) to 0.5, then to 1.0. What happens to the arrows on the grid?
- **B3.** Slide 12: in the maze picture, every step costs −1. What is the value of the cell right next to the trophy? Of the cell where the agent starts? What does a value of −8 mean in steps?

**Ask**

> Here is a slide from my lecture: “[paste slide 12 text about V and Q]”. Explain the difference between Vπ(s) and Qπ(s, a) with a small grid example. Then explain why an agent with Q can choose actions without knowing the environment’s transition probabilities, but an agent with only V cannot.

> If π(Right∣s₅) = 0.7 and π(Up∣s₅) = 0.3, and the agent samples 100 actions, how many will be Right?

Your own prompt: for example, ask whether the robot on slide 5 is model-based or model-free, and what it would need to become model-based (slide 13).

**Verify:** compare the AI’s “how many will be Right?” answer with your counts from B1. Does the AI say *exactly* 70, or *about* 70? Which is correct, and why? Check its model-based/model-free answer against slide 13’s definitions.

---

## Station C. Grid World by hand (slides 15–20)

The demos use this rule for slipping: the agent moves as intended 90% of the time, and the other 10% is **shared equally among the other neighbouring squares**. Bumping into the edge gives −1 and the agent stays. **Tell the AI this rule**, or it will guess.

**Explore (no AI)**

- **C1.** Slide 16: put the agent on **s₈** and try **Right** 100 times. How many went as intended? Then put it on **s₃** and try **Right** 100 times. What is the average reward, and why is it negative?
- **C2.** Slide 18: step to the end. Record the four action values for s₈ (Right, Up, Left, Down).
- **C3.** Slide 19: *Run to convergence* with γ = 0.9, slip 10%. Record V(s₁), V(s₅), V(s₈). Then tick **s₆ is a cliff**, run again, and record V(s₃) and the arrow in s₃.

**Ask**

> Grid World: 3×3 grid, states s₁ to s₉ in rows (s₁ s₂ s₃ / s₄ s₅ s₆ / s₇ s₈ s₉). s₉ is the goal: entering it gives +10 and the episode ends. Moving off the grid gives −1 and the agent stays. Other moves give 0. Each action goes as intended with probability 0.9; the other 0.1 is shared equally among the other neighbouring squares. γ = 0.9, and all V values are currently 0. Compute Q(s₈, a) for a = Right, Up, Left and Down. Show every term.

> In the same Grid World, s₆ becomes a cliff: entering it gives −10 and the episode ends. Explain why the best action in s₃ changes from Down to Left.

Your own prompt: for example, ask why the slide 18 example says “V(s9) = 10” but uses 0.0 for s₉’s future value.

**Verify:** compare all four Q values with your C2 numbers. Compare the cliff explanation with what you saw in C3. Look at Q(s₃, Down) on slide 19 with the cliff on (click s₃). Is it what the AI predicted?

---

## Station D. Going deep (slides 22–27)

**Explore (no AI)**

- **D1.** Slide 22: press *Show the greedy action per state*. Write the greedy policy. Which state is a tie?
- **D2.** Slide 23: set the grid side to 100 and record the number of Q-values. Set the screen pixels to 84 × 84 and record the number of possible states.
- **D3.** Slide 24: step through the actor and critic. Which network outputs a single number, and which outputs a probability for each action?
- **D4.** Slide 27: highlight *Actor-Critic*. Which algorithms light up?

**Ask**

> Here are two tables from my lecture: “[paste the slide 26 and slide 27 tables]”. Explain in simple terms (1) why value-based methods like DQN are restricted to discrete actions, (2) what experience replay and target networks do in DQN, and (3) why REINFORCE has high variance. Keep each answer under 80 words.

> How many different 84×84 grayscale images are there if each pixel has 256 levels? Give the answer as a power of 10 and show how you got it.

Your own prompt: for example, ask which algorithm from slide 27 you would choose to teach a robot arm to reach for a cup, and why.

**Verify:** compare the AI’s power of 10 with slide 23. Check the AI’s algorithm explanations against the *Key Advantage* and *Key Disadvantage* columns on slide 26. Does its robot-arm recommendation match the *Use Case* column on slide 27?

---

## Teach-backs (7 min each)

For each station, in turn:

1. **Teacher (3 min):** explain your station using your 3 bullets and **at least one demo on the slides**. No reading from the AI.
2. **Listener (2 min):** pick **one** claim the teacher made and check it on the slides. Write it down with ✅ or ❌ and your initials.
3. **Listener:** answer the teacher’s quiz question **without the AI**. The teacher marks it.

## Catch the AI, together (6 min)

Write **one prompt** about anything in the deck that makes the AI give a **wrong** answer. Then prove it’s wrong with a demo or a calculation from the deck.

| Your prompt | What the AI said | Why it’s wrong (slide + numbers) |
|---|---|---|
| | | |

Ideas that often work: exact counts from random sampling, the index of a reward (γ⁹ or γ¹⁰?), Grid World values when you *don’t* tell it the slip rule, which algorithm is on-policy.

## Exit ticket, alone, no AI (4 min)

Close the chats. **Each partner answers on their own half of the sheet.** Don’t compare until both are done.

**E1.** Name the four things in the agent–environment loop, and say which one is the agent’s **only** learning signal.

**E2.** With γ = 0.9, is +10 three steps from now worth more or less than +8 right now? Show the multiplication.

**E3.** In one sentence: why did the agent on slide 19 avoid walking past the cliff even though the path is shorter?

**E4.** Why can’t we store a Q-table for an Atari game played from pixels, and what replaces it?

## What to put in your repository

**Each partner** adds this folder to **their own** CSC173 repository. The two copies of `answers.md` and `ai-log.md` must **match**: write them once together, then both partners commit the same files.

```text
student-csc173-repository/
└── activities/
    └── 05/
        ├── answers.md     # warm-up, stations, teach-backs, Catch the AI, exit tickets
        └── ai-log.md      # both partners' AI logs
```

You can type straight into the files on GitHub (*Add file → Create new file*), or write them elsewhere and upload them. A photo of a hand-drawn calculation is fine: add it to the folder as a JPG or PNG and link it from `answers.md`.

### `answers.md` template

```markdown
# Ask, Verify, Teach: Deep RL
Pair number: ·  Partner 1: (name, student ID, AI tool) ·  Partner 2: (name, student ID, AI tool) ·  Partner 3 (group of 3 only):

## Warm-up (each partner, before comparing)
Partner 1: W1 … W2 … W3 …
Partner 2: W1 … W2 … W3 …

## Station A (Partner 1)
Explore: A1 … A2 … A3 …
Verify: (each checkable AI answer, ✅/❌ and why)
Summary (3 bullets):
Quiz question for Partner 2 (answer at the bottom of this file):

## Station B (Partner 2)
(same headings as Station A)

## Station C (Partner 1)
(same headings)

## Station D (Partner 2)
(same headings)

## Teach-backs
For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

## Catch the AI
Prompt: · What the AI said: · Why it's wrong (slide and numbers):

## Exit ticket (each partner alone, no AI)
Partner 1: E1 … E2 … E3 … E4 …
Partner 2: E1 … E2 … E3 … E4 …

## Quiz answers
```

### `ai-log.md` template

```markdown
# AI logs
## Partner 1 (tool: …)
| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|

## Partner 2 (tool: …)
| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|
```

## How to submit

1. Finish `answers.md` and `ai-log.md` together. One partner shares the final files with the other (for example, by message or a shared drive), so both have **identical** copies.
2. **Each partner** commits and pushes `activities/05/` to **their own** repository.
3. Each partner copies the **commit hash** of their own push. On GitHub, open your repository, click the commit count (the clock icon), and copy the full hash of your latest commit. From a terminal, run `git log -1 --format=%H`.
4. On Moodle, **each partner** submits:
   - **your own** repository URL, and
   - **your own** commit hash.

Only the version at each commit is checked. The two copies are compared: if they don’t match, both partners lose the points for the parts that differ. Pushing again after the end of class does not change your submission.

---

## Rubric (20 points, one grade per pair)

| Criterion | Points | Full marks when |
|---|---|---|
| Warm-up | 1 | Both partners answered alone before comparing. |
| Stations (4 × 2) | 8 | For each station: the Explore numbers match the demos (1), and every checkable AI answer is marked ✅/❌ with a reason (1). |
| Teach-backs | 4 | For each station, the listener checked one claim on the slides and answered the quiz question (initials on the sheet). 1 point per station. |
| Catch the AI | 3 | A real AI mistake (1), proved wrong with a specific slide and numbers (2). |
| AI logs | 2 | Both partners’ logs in `ai-log.md` are complete, with their own prompts. |
| Exit ticket | 2 | Both partners answered alone, without AI, and correct in substance (1 each). |

Pasted AI text with no verification marks loses the points for that station.
## Rules

- Both partners commit the **same** `answers.md` and `ai-log.md` to their **own** repositories. Both names at the top of `answers.md`, marked Partner 1 and Partner 2 (and Partner 3 for the group of 3), with the AI tool each partner used.
- The repository is public: no grades, passwords, API keys or other credentials, and no screenshots showing anyone’s personal information.
- During a round, work on your own station only.
