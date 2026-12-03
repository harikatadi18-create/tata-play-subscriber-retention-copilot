
"""Structured ticket extraction using LangChain and Pydantic."""

import json
from pathlib import Path

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser

from src.schemas import TicketRecord
from src.llm_client import call_llm, reset_usage, save_usage


ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT_FILE = ROOT / "outputs" / "ticket_extractions.jsonl"


def convert_messages(messages):
    """Convert LangChain messages into API message dictionaries."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": role_map[m.type], "content": str(m.content)}
        for m in messages
    ]


def build_extraction_chain():
    """Build the prompt, LLM stage, and Pydantic parsing chain."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    response_capture = {"raw": None}

    def call_prompt(prompt_value):
        """Call the LLM and capture its raw response."""
        raw = call_llm(convert_messages(prompt_value.to_messages()))
        response_capture["raw"] = raw
        return raw

    llm_stage = RunnableLambda(call_prompt)
    retry_chain = llm_stage | parser

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR. Extract the ticket information accurately. "
            "Use only the supplied ticket. If a subscriber ID is absent, "
            "use null. Follow the required JSON schema.\n{format_instructions}",
        ),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | retry_chain
    return chain, prompt, retry_chain, response_capture


def extract_one(chain, prompt, retry_chain, response_capture, ticket_text, ticket_id):
    """Extract one ticket, retrying validation failures up to two times."""
    messages = prompt.invoke({"ticket_text": ticket_text}).to_messages()

    for attempt in range(1, 4):
        response_capture["raw"] = None

        try:
            if attempt == 1:
                record = chain.invoke({"ticket_text": ticket_text})
            else:
                record = retry_chain.invoke(
                    ChatPromptValue(messages=messages)
                )

            return {
                "ticket_id": ticket_id,
                "status": "valid",
                "attempts": attempt,
                "record": record.model_dump(),
            }

        except Exception as error:
            raw = response_capture["raw"]

            if raw is not None:
                messages.append(AIMessage(content=raw))

            if attempt == 3:
                break

            messages.append(
                HumanMessage(content=f"VALIDATION ERROR: {error}")
            )

    return {
        "ticket_id": ticket_id,
        "status": "manual_review",
        "attempts": 3,
        "record": None,
    }


def main():
    """Process all tickets and save structured extraction results."""
    tickets = pd.read_csv(DATA_FILE)

    chain, prompt, retry_chain, response_capture = build_extraction_chain()

    results = []
    reset_usage()
    mock_llm.reset()

    for _, ticket in tickets.iterrows():
        result = extract_one(
            chain,
            prompt,
            retry_chain,
            response_capture,
            str(ticket["text"]),
            str(ticket["ticket_id"]),
        )
        results.append(result)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    save_usage()

    valid = sum(r["status"] == "valid" for r in results)
    manual = sum(r["status"] == "manual_review" for r in results)

    print(f"Total tickets: {len(results)}")
    print(f"Valid: {valid}")
    print(f"Manual review: {manual}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
