# Belegt, explained without jargon

[English](#english) · [Deutsch](#deutsch) · [Video (1 min)](https://github.com/user-attachments/assets/0f6e6839-89fc-461e-bd2b-5edbee6cd1b3)

## English

**The problem.** A company wants to know: "May we use AI software that reads our employees' emotions?" The answer is somewhere in hundreds of pages of law. A chatbot replies in seconds, but it can make things up, and you can't tell from the reply.

**What Belegt does.** You type the question in everyday German. Belegt finds the matching passages in five laws, writes a short answer and highlights the sentence it relies on. In this case: prohibited, except for medical or safety reasons. Article 5 of the EU AI Act stands right beside it.

![The answer on the left, the highlighted sentence from the EU AI Act on the right](answer.png)

**What makes it different.** Belegt doesn't take the AI's word for it. A separate piece of ordinary code compares every quote with the law, word for word. If the quote isn't there, you don't see the answer. And if the laws don't say, Belegt tells you it found nothing.

![Belegt says it found no passage that answers the question about a registration fee](not-found.png)

**How well it works.** Before the final test, 25 questions were set aside. Of the 20 the laws do answer, Belegt cited the right section for 18. It correctly turned down all 5 that the laws don't answer. That is a small test, and the [full results](results.md) list the mistakes too.

**What it can't do.** It proves that a quote is real. It can't prove that the conclusion is right, and it is not legal advice. An answer takes about 40 seconds on a laptop without a graphics card.

**What building it involved**

| Part | In plain words |
|---|---|
| Search by meaning | Finds the right passage even when the question uses other words than the law |
| Local AI model | The AI runs on your own computer, so questions stay there and there are no usage fees |
| Quote and number check | Ordinary code that gives the same result every time |
| Testing | Fixed questions with known answers, asked again after changes |
| Access rights | Each document can be limited to certain groups of people. There is no sign-in yet |
| Connections | Works as a web page and as a tool that other AI assistants can use |

Belegt was built with AI coding agents, and planned, checked and decided by a person.

## Deutsch

**Das Problem.** Ein Unternehmen will wissen: „Dürfen wir eine KI-Software einsetzen, die die Gefühle unserer Beschäftigten auswertet?“ Die Antwort steht irgendwo auf Hunderten Seiten Gesetzestext. Ein Chatbot antwortet in Sekunden, kann aber etwas erfinden, und der Antwort sieht man das nicht an.

**Was Belegt macht.** Du stellst die Frage in normalem Deutsch. Belegt sucht die passenden Stellen in fünf Gesetzen, schreibt eine kurze Antwort und markiert den Satz, auf den sie sich stützt. In diesem Fall: verboten, außer aus medizinischen Gründen oder Sicherheitsgründen. Artikel 5 der KI-Verordnung steht direkt daneben.

**Was daran anders ist.** Belegt verlässt sich nicht auf die KI. Ein eigenes, gewöhnliches Programm vergleicht jedes Zitat Wort für Wort mit dem Gesetz. Steht das Zitat dort nicht, wird die Antwort nicht gezeigt. Und wenn die Gesetze nichts dazu sagen, sagt Belegt, dass es nichts gefunden hat.

**Wie gut es funktioniert.** Für den letzten Test wurden 25 Fragen zurückgelegt. Von den 20 Fragen, die die Gesetze beantworten, nannte Belegt bei 18 die richtige Stelle. Alle 5 Fragen, auf die die Gesetze keine Antwort geben, hat es richtig abgelehnt. Das ist ein kleiner Test, und in den [Ergebnissen](results.md) stehen auch die Fehler.

**Was es nicht kann.** Belegt zeigt, dass ein Zitat echt ist. Ob die Schlussfolgerung stimmt, kann es nicht beweisen, und es ist keine Rechtsberatung. Eine Antwort dauert auf einem Laptop ohne Grafikkarte etwa 40 Sekunden.

**Technik in einem Satz.** Python, FastAPI, PostgreSQL mit pgvector, ein lokales Sprachmodell über Ollama, Docker und eine MCP-Schnittstelle für KI-Assistenten.

Belegt wurde mit KI-Programmieragenten gebaut. Geplant, geprüft und entschieden hat ein Mensch.

---

*The video and pictures show the real page. The answers are replayed from a [recorded test run](../evals/results/20261219T132214Z_eu-recht_dev_qwen-4b.json) with qwen3.5:4b (questions q14 and q22), and the waiting time is sped up.*
