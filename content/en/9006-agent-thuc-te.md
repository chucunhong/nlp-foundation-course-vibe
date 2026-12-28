---
title: Agents in practice: tools, permissions, recovery, evaluation
---
A demo agent runs once and, with luck, looks great. A real one runs thousands of times, on unfamiliar data, with tools that **have consequences**. This lesson is about the code around the model that makes this safe.

## Do you need an agent?

Four questions; if any answer is no, use a fixed workflow. Does the task have **many steps that are hard to specify in advance**? Is the value worth the cost? Is the model **capable** of this kind of work? Can errors be **detected and undone**?

## Errors compound, and the remedy

At 95% per step, 20 steps succeed only $0.95^{20}\approx36\%$ of the time. The remedy is not "a slightly better model" but **checking and retrying**:

::code 1::

So invest in things that **can be checked**: tests, types, reading back after a write.

::play retry::

## Tool design

- **Few and clear**: verb names, descriptions that say *when to use it and when not to*. Two similar tools invite wrong choices.
- **Errors that guide**: "No customer 17. Use `search_customer` to find the id", not just "404".
- **Compact results**: paginate, let the model select fields; do not return 50,000 tokens of JSON.
- **Hard to misuse**: absolute paths, enums, ISO dates.
- Separate **reading** from **writing**; writes take an **idempotency key**.

## The executor: where the rules live

The model *proposes*; your code *decides*. Four minimum rules: validate arguments, prevent repeats, ask for approval, enforce a budget.

::code 2::

Only **read** tools, or tools with an idempotency key, may be retried automatically after a timeout: the first attempt may have succeeded without us knowing.

## State and recovery

An agent that runs for 2 hours will be interrupted at some point. Save after **every step**: history, plan, keys already used. After a restart, read the log and continue rather than starting over. Set hard limits: steps, money, time. Detect **loops**: the same call with the same arguments three times.

## Permissions

1. A sandbox for code, an allow-list for the network. 2. Secrets never enter the context; the executor attaches them. 3. Rights **equal to the calling user**, not a shared admin account. 4. Web pages and email are **data**, not commands ([[an-toan]]). 5. Avoid the dangerous trio in one agent: **private data + untrusted content + a way to send things out**.

## Evaluating agents

- **Outcomes**: check the final state (is the database right, do tests pass), not step-by-step similarity to one reference path.
- **Several runs** per task: report both "right at least once" and "right **every** time" ($p^k$). Customers feel the second number.
- Cost, steps, how often a human was asked, and **forbidden actions** (must be 0).
- Read 20 failure logs before editing the prompt. Turn every real failure into a test.

::more Component metrics: where did it break?::

**When the outcome is wrong, where did it break?** The outcome says *that* it failed; component metrics say *where*. The names below follow [DeepEval](https://deepeval.com/docs/metrics-introduction):

| Metric | Question | How it is computed |
|---|---|---|
| Tool correctness | did it call the right tools? | correct calls / all calls |
| Argument correctness | were the arguments right? | calls with correct arguments / all calls |
| Plan quality, plan adherence | is the plan good, and was it followed? | an LLM compares task with plan, plan with steps |
| Step efficiency | were there wasted steps? | an LLM compares the task with the executed steps |
| Knowledge retention | did it forget what the customer said? | turns without forgetting / all assistant turns |
| Role adherence | did it stay in role? | turns in role / all assistant turns |
| Conversation completeness | were the customer's intentions met? | satisfied intentions / all intentions |

Use them to **diagnose**, not as a substitute target for the outcome: an agent can follow its plan, call the right tools and still refund the wrong person.

::end::

**User simulation.** A conversational agent cannot be graded with fixed questions, because the customer's next message depends on the agent's last one. τ-bench has an LLM **play the customer** with a private goal (change a ticket, return an item), then compares the final **database state** with the correct one. The trap: simulated customers are too cooperative, too articulate, or reveal everything in the first message. The fix: let the customer reveal information piece by piece, add impatient or vague personas, and read a sample of conversations to separate **the simulator's mistakes** from the agent's.

## A quick start with an SDK

Writing the loop yourself builds understanding ([[agent]]); products should use an existing SDK. An example with Anthropic's tool runner (beta):

```py
import anthropic
from anthropic import beta_tool

client = anthropic.Anthropic()

@beta_tool
def search_orders(customer_id: str) -> str:
    """List a customer's recent orders. Use it before answering any question about an order.

    Args:
        customer_id: The id returned by the login service, for example "c_123".
    """
    return "order 7: 2 books, shipped 2026-12-20"          # your permission check goes inside the tool

runner = client.beta.messages.tool_runner(
    model="claude-opus-5-6", max_tokens=16000, tools=[search_orders],
    messages=[{"role": "user", "content": "Where is my last order? My id is c_123."}],
)
final = runner.until_done()
print(final.stop_reason, [b.text for b in final.content if b.type == "text"])
```

Always look at `stop_reason` before using the result: running out of tokens, refusing, and finishing are three different things. Other vendors have similar SDKs; tools shared across products are best written as an **MCP** server. Several vendors also host the loop and the sandbox for you, in exchange for depending on them and leaving session data there.

```quiz
Q: 20 steps at 95% each: what is the completion rate, and what is the fix?
A: About 36%. Add checks that detect errors and retry, rather than just hoping for a better model.
Q: What is an idempotency key for?
A: Repeating the same write returns the earlier result instead of performing it twice.
Q: What is the dangerous trio?
A: Private data, untrusted content, and an outbound channel in the same agent.
Q: Why grade agents by final state?
A: Many paths are valid; what matters is that the real result is right and no forbidden action occurred.
```
