# How to check `a_relations_review.csv` (about 20 minutes)

Each row is one relation the system extracted, with the sentence it came from (`evidence`).
For each row fill in:

- `correct`: `y` if every part is right (subject, metric, value, kind, period), `p` if partly
  right (say which part is wrong in `correction`), `n` if wrong.
- `correction`: what it should be, in your own words.
- then set `status` to `checked`.

`kind` meanings: `level` = the reported amount; `prior` = last year's comparison amount;
`change_up` / `change_down` = a percentage increase / decrease; `share` = "accounted for X% of";
`guidance` = an outlook / forecast amount. `period_source = document` means the period was not
in the sentence and was taken from the document's quarter (an inference).

These 50 rows were sampled at random (seed 7) and do NOT include the 30 sentences Claude used
to develop the rules (`a_relations_devset_used_by_claude.csv`), so your check is a fair test.
