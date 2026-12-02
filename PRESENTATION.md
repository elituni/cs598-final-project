# Task 10 speaking notes and live demo

[Open Task 10 in Google Slides](https://docs.google.com/presentation/d/1HHBfrN_nqNtPsjy0aWV2tS9XD-7T379LLyIlaMEj_0E/edit#slide=id.h262e69d8bf574b8b_0_0)

These are cues to say aloud. Allow about 10–12 minutes for the deck and another 2–3 minutes for the demo and code tour. Pause on the opening result, the worked miss-rate gap, and the held-out comparison. The slide numbers below are relative to the Task 10 section.

## Opening

1. **Research question.** “If we add a second AI reviewer, will it catch reports the first one misses, or will they tend to miss the same ones? We built a certificate that measures that from past expert screening decisions.”
2. **Four reviews.** “We used four biomedical review archives, covering lopinavir–ritonavir, ivermectin, acupuncture for Raynaud syndrome, and SSRIs. The eligible archives range from 213 to just over 3,100 reports. The Advance counts on the bottom of each card turn out to matter most for measuring shared misses.”
3. **Result first.** “Qwen and Luna showed meaningful dependence on the lopinavir–ritonavir and ivermectin archives. Luna’s miss rate was about 54 and 79 percentage points higher, respectively, when Qwen also missed. Qwen had no misses on Advances in the other two archives, so those cases were inconclusive.”

## Certification

4. **Transition.** “First I’ll show what goes into a certificate and how we get those numbers.”
5. **Expert decisions.** “The expert reads the title and abstract. Advance means send the report to full-text review. Drop means exclude it at this stage. That original decision is our reference.”
6. **Separate votes.** “Both models see the same report and the same eligibility criteria. Each model casts its own vote without seeing the expert label or the other model’s answer.”
7. **Every Advance.** “We scored all 137 eligible expert Advances. The independence check needs to see reports the first model actually missed, and those can be rare.”
8. **Sampled Drops.** “We randomly sampled 36 expert Drops from each review. Those 144 reports let us estimate how often the models advance reports the experts dropped.”
9. **Qwen.** “Our first reviewer was Qwen3.5-4B running locally on a CPU. We recorded a single decision token for each report.”
10. **Luna.** “Our second reviewer was GPT-6 Luna in Codex, using low reasoning. We gave it at most eight reports in each fresh context.”
11. **Join by ID.** “After both models have voted, we match the votes and the expert decision using a report ID. That produces one joined row per report.”
12. **Two errors.** “A false exclusion drops an expert Advance. A false advance moves forward an expert Drop. The agreement rule drops a report only when both models vote Drop.”
13. **Source error rates.** “Both Qwen alone and the pair missed four of the 78 expert Advances, just above our five-percent benchmark. Luna alone missed 38. On the Drop side, the agreement rule advanced 29 of the 36 sampled reports.”
14. **Rescues.** “The bottom row is the one to look at. Qwen dropped four expert Advances. Luna advanced zero of those four, so adding its vote rescued none of them.”
15. **Example.** “Here’s one of the four. Luna read ‘mild or moderate’ as evidence that the patients were outside the eligible hospital setting. Disease severity and hospitalization are different facts. The expert advanced the report, and both models dropped it. Qwen’s saved output is a vote only.”
16. **Decision rule.** “Among expert Advances, compare Luna’s miss rate when Qwen misses with its rate when Qwen advances. If the whole interval falls inside three points on either side of zero, we call the errors practically independent. If it’s entirely above or below that band, we call the dependence meaningful. Reaching a boundary or having a possibly empty comparison group makes the finding inconclusive.”
17. **Worked example.** “Luna missed four out of four when Qwen missed, or 100 percent. It missed 34 out of 74 when Qwen advanced, or about 46 percent. Subtract them and you get plus 54.1 percentage points.”
18. **What the interval measures.** “Because we scored all the Advances, we know those rates for this archive and these model votes. We sampled Drops, so their rates have sampling uncertainty. We check transfer separately on other reviews.”
19. **Example interval.** “For the source review, about 81 percent of the sampled expert Drops moved forward under the pair rule. The archive interval runs from about 60 to 94 percent, entirely above our 30-percent benchmark.”
20. **Pair versus Qwen.** “Across all 281 scored reports, the agreement rule made exactly the same decisions as Qwen alone. Every time Qwen dropped something, Luna dropped it too.”
21. **Ablations.** “The confidence check changed none of the paired decisions. A verbatim quote requirement reduced shared misses from four to two in the source and from two to zero in ivermectin. It also excluded fewer reports.”

## Evaluation

22. **Transition.** “We now have a finding for one archive. The next question is whether it holds up on a different review.”
23. **Review roles.** “We first replayed the earlier Wilson calculation as a check. Lopinavir–ritonavir was the source. Ivermectin and Raynaud were held out for transfer. The SSRI review was reserved for the audit experiment.”
24. **How we compare.** “A source finding is confirmed when the target gives the same conclusive finding, contradicted when the target gives a different one, and unresolved when target evidence is inconclusive. We also track when the source can’t make a conclusive finding.”
25. **What transferred.** “Ivermectin confirmed positive dependence and the pair missed two of 30 expert Advances. Raynaud gave no conclusion on dependence because Qwen missed none. The pair missed zero of four expert Advances there, which is within the error benchmark for that archive.”
26. **Using a finding.** “We replayed two possible user choices. Always using the pair would have used it on one target that passed the miss-rate benchmark and one that failed. Requiring a pass on the source would have skipped both. The certificate gives the findings, and the user chooses what to do with them.”
27. **Targeted audit.** “In each replay, we reveal 24 Luna votes. One method samples randomly within the two expert classes. The targeted method uses the expert labels and more Qwen votes to look for Qwen’s misses first, then samples the other groups.”
28. **What targeting changed.** “On ivermectin, targeting narrowed the average gap interval from about 139 to 45 points. It captured both Qwen misses every time. On SSRIs, Qwen made zero misses, so there was no miss group to target and the finding stayed unresolved.”

## Next step

29. **Transition.** “The next step is to see whether building the certificate from several source reviews helps its findings travel.”
30. **Two source designs.** “One certificate uses just the lopinavir–ritonavir source. The other uses a fixed mixture of the four existing reviews. We use the same models and held-out targets for both.”
31. **Equal number of reports.** “Each primary design uses 78 expert Advances and 36 expert Drops. The single-review source gets those from one review. The multi-review source gets them from four.”
32. **Equal review weight.** “We calculate the paired vote rates within each review and expert class, then give each review equal weight. We’ll show the individual review results alongside the combined result.”
33. **Larger source as a secondary check.** “We’ll also try using all 281 saved source reports. That tells us what happens when we broaden the mix and increase the amount of source evidence.”
34. **Four models, six pairs.** “We plan to use Qwen, Gemma, Llama, and Mistral. Each model votes once per report. We reuse those votes to form the six pairs.”
35. **New reviews.** “We aim for three to five new biomedical reviews. Cardiac surgery and anhedonia are leads. We’re checking access to the titles and abstracts, actual screening criteria, and original expert screening decisions.”
36. **Target sampling.** “On each new review, we’ll score every eligible expert Advance and up to 400 randomly selected expert Drops. We’ll fix the sample size before opening model results.”
37. **Matched evaluation.** “For every model pair and target review, we’ll compare both frozen source findings with the exact same held-out result.”
38. **What we’ll count.** “Our main measure is the share of all planned comparisons where the target confirms the source’s dependence or independence finding. We’ll also show how often each source can make a call, how often it’s contradicted, and how often the target is unresolved. Error-rate findings get their own comparison.”
39. **Close.** “The pilot asks whether a broader source gives us more findings we can confirm on a new review. The first few reviews will tell us how often that happened in this study.”

## Live demo

Switch to the terminal just after slide 25, when the audience has seen both the source calculation and the held-out results. Return to slide 26 after the demo.

### Set up before sharing your screen

Open the repository in a terminal and the editor. Zoom the terminal so the audience can read the summary. Open [certifier/core.py](certifier/core.py) at `dependence`, [certifier/replay.py](certifier/replay.py) at `compare`, and this guide. Rehearse with the same three commands below. Then make a new temporary directory for the live run.

```sh
result_dir=$(mktemp -d)
```

### Show three things

1. **One report and three decisions** (20–30 seconds).

   ```sh
   python3 -m certifier.replay case
   ```

   Say “This is one report from our source archive. The expert advanced it, and both models dropped it. The certifier starts from rows like this, joined after both models vote.”

2. **Issue the source certificate** (30–45 seconds).

   ```sh
   python3 -m certifier.replay source --output "$result_dir"
   ```

   Point to `4 of 78` and `+54.1 percentage points`. Say “We’re recomputing the certificate live from saved votes. The first number is the pair’s false exclusions. The second compares Luna’s miss rates in the two groups.” If asked to see the certificate itself, open `source-certificate.json` in the result folder and search for `independence_on_advances`.

3. **Check the two held-out reviews** (30–45 seconds).

   ```sh
   python3 -m certifier.replay targets --output "$result_dir"
   ```

   Say “Ivermectin repeated the dependence finding. Raynaud left dependence unresolved, even though the pair’s false-exclusion rate was zero on those four reports. That’s why the certificate reports dependence and error rates separately.”

### Show the professor the code (45–60 seconds)

- In [certifier/core.py](certifier/core.py), show `dependence`. Point to the two calls to `conditional_rate`, the subtraction, and the check against the tolerance band.
- In [certifier/replay.py](certifier/replay.py), show `compare`. Point to the three outcomes for a conclusive source finding when the target agrees, disagrees, or is inconclusive.
- If the professor asks where the uncertainty comes from, open [certifier/bounds.py](certifier/bounds.py) and show `upper_count`, which inverts a hypergeometric tail for sampling without replacement.

The three demo steps use the bundled votes. If you need to repeat the run, set `result_dir=$(mktemp -d)` again. If terminal sharing fails, use slides 15, 17, and 25 in that order to show the same example, source calculation, and held-out checks.
