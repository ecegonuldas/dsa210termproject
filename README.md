# PromptSense
**Can my opening message predict whether I will send at least two more messages in the same ChatGPT conversation within 24 hours?**

DSA210 · Study plan prepared before inspecting the export

## Why this question matters

A short question can lead to a long exchange. I want to find out whether the meaning of my opening message adds predictive value beyond its length, timing and my recent usage patterns. Continuing a conversation can reflect curiosity, corrections or a new task. It cannot establish satisfaction or answer quality.

## Personal data and outcome

Each conversation contributes one observation. I will use my own messages and timestamps from my personal export. On the active branch, I will count distinct subsequent user turns within 24 hours of the first visible user message. Edits and regenerated answers do not count as extra turns. I will exclude missing timestamps, attachment-only openings and incomplete observation windows, and report exclusions.

## Planned comparison

| Prediction method | Information available at the opening turn |
| --- | --- |
| Constant probability | Training-set continuation rate |
| Basic logistic regression | Length, language, time and code markers |
| Basic + history | Also recent usage and prior continuation rates from completed windows |
| Basic + embeddings | Also multilingual text vectors from the opening message |
| Full model | Basic features, history and embeddings |

**Primary hypothesis.** Adding embeddings to basic features and history will lower the Brier score, the mean squared error of the predicted probabilities. The comparison with and without history will help separate its contribution.

## Evaluation

- Reserve the latest conversations for testing. Use earlier periods for training and validation. Remove overlapping outcome windows at split boundaries and check for near-duplicate prompts across splits.
- Fit scaling and any dimensionality reduction only on training data. Choose regularization on validation data.
- Compare predictions on the same test conversations. If data permits, estimate uncertainty in Brier score differences using a paired bootstrap over time blocks.
- Report how results vary across 1, 2 and 3 follow-ups and 6, 24 and 72 hours on a common eligible sample. Keep the primary definition fixed.
- If either outcome is rare, prioritize descriptive results and report uncertainty. Deleted chats and the unseen assistant reply limit interpretation. Findings concern one user.

## Privacy

Keep the full export outside the repository. Process it locally. Publish only code and reviewed aggregate results. Never commit prompts, attachments, embeddings or notebook outputs containing personal data.
