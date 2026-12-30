# Counts of the experts

How often each expert of a model was asked for while it wrote answers: one number for each layer and expert, and beside it a file with the sums. A first start places the experts by them (`counted_experts` in `../common.sh`),
later ones by what the server has counted itself. There is no text in these files. They come from questions a release is tested with, never from anyone's conversations.

| Model | What was asked |
|---|---|
| `nemochonk-flash-422b` | The acceptance run of commit `951702c07e` on an empty data folder: the server's own warm-up; five answers behind 100,000 tokens of this repository's source code; four conversations of 25,000 tokens of the same, side by side; a picture of one colour; passwords to be found again. 129 lookups an expert. It leans towards code: by it the cards hold 82 % of the experts a wider mix asks for, 50 % without a count |
| `qwen3.8-flash-next` | The first acceptance start of a release on an empty data folder: 142 requests, all of them made by test programs, six of them texts of some 200,000 tokens (hence the many lookups while reading). 368 lookups an expert |
| `nemochonk-nano-95b` | Questions a release is tested with. 470 lookups an expert |
| `deepseek-v4.1-flash` | Questions a release is tested with. 113 lookups an expert |
