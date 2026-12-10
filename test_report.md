# RAG Chatbot Test Report

Record the actual chatbot response after running each test. Do not mark a test as passed until you have checked the answer and retrieved source records.

| No. | Test question | Expected behavior / answer | Actual answer | Grounded? |
|---:|---|---|---|---|
| 1 | What is the minimum attendance requirement? | State that at least 75% attendance is required. | Pending | Pending |
| 2 | How long are undergraduate programs? | State that they last four years. | Pending | Pending |
| 3 | Can I pay tuition in parts? | State that fees can be paid in two installments per academic year. | Pending | Pending |
| 4 | What sports can I play on campus? | Mention basketball, cricket, badminton, and indoor games. | Pending | Pending |
| 5 | How do I apply to the college? | Explain the online application form and required documents. | Pending | Pending |
| 6 | Is accommodation available for students? | State that hostel accommodation is available for male and female students, subject to room availability. | Pending | Pending |
| 7 | When is the administrative office open? | State 9 AM to 5 PM, Monday through Friday. | Pending | Pending |
| 8 | Does the college help students find internships? | Explain that the placement cell shares opportunities and conducts preparation sessions. | Pending | Pending |
| 9 | Does the college have a campus in London? | Return the exact dataset refusal sentence. | Pending | Pending |
| 10 | What is the average salary offered to graduates? | Return the exact dataset refusal sentence. | Pending | Pending |

## Evaluation criteria

- **Correctly grounded:** Every factual claim is supported by the displayed retrieved records.
- **Correct refusal:** The answer is exactly `I could not find this information in the provided dataset.` when the dataset does not contain the answer.
- **Not grounded:** The response adds unsupported details or gives an answer despite insufficient context.

## Test summary

- Total tests: 10
- Passed: To be completed after execution
- Failed: To be completed after execution
- Notes / improvements: To be completed after execution
