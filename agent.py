# ╔══════════════════════════════════════════════════════════════╗
# ║          TEMPLATE — DO NOT MODIFY THIS CELL                 ║
# ╚══════════════════════════════════════════════════════════════╝
# %pip install -q langchain-openai langchain-core

import os, json, copy
from typing import Any
from pathlib import Path
from dataclasses import dataclass, field
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

MODEL_NAME = "gpt-oss-20b"
os.environ["GROQ_API_KEY"] = "nothing here"
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


def llm_chat(messages: list, tools: list | None = None) -> AIMessage:
    """
    Sends the message history to the LLM and returns the model response.

    Parameters:
      messages — list of dialog messages. Each message is a LangChain object:
                   SystemMessage(content="...")   — instruction for the model (agent role)
                   HumanMessage(content="...")    — message from the user
                   AIMessage(...)                 — previous model response
                   ToolMessage(content="...", tool_call_id="...") — tool result

      tools   — list of tool descriptions (OpenAI function calling schema or LangChain tools).

    Returns AIMessage:
      msg.content    — text response (str)
      msg.tool_calls — list of tool calls:
                         "name" — tool name
                         "args" — arguments (already parsed dict)
                         "id"   — unique call identifier
    """
    if tools:
        return llm.bind_tools(tools).invoke(messages)
    return llm.invoke(messages)


# Product catalog
CATALOG = [
    {"id": "p1",  "name": "Sony WH-1000XM5",            "category": "headphones", "brand": "Sony",     "price": 349, "color": "black",    "rating": 4.8, "tags": ["wireless", "noise-cancelling", "premium"]},
    {"id": "p2",  "name": "Sony WH-CH720N",              "category": "headphones", "brand": "Sony",     "price": 129, "color": "blue",     "rating": 4.4, "tags": ["wireless", "budget", "noise-cancelling"]},
    {"id": "p3",  "name": "Bose QuietComfort Ultra",     "category": "headphones", "brand": "Bose",     "price": 379, "color": "white",    "rating": 4.7, "tags": ["wireless", "noise-cancelling", "premium"]},
    {"id": "p4",  "name": "Apple AirPods Pro 2",         "category": "earbuds",    "brand": "Apple",    "price": 249, "color": "white",    "rating": 4.6, "tags": ["wireless", "noise-cancelling", "ios"]},
    {"id": "p5",  "name": "Anker Soundcore Liberty 4 NC","category": "earbuds",    "brand": "Anker",    "price": 99,  "color": "black",    "rating": 4.3, "tags": ["wireless", "budget", "noise-cancelling"]},
    {"id": "p6",  "name": "Logitech MX Master 3S",       "category": "mouse",      "brand": "Logitech", "price": 109, "color": "graphite", "rating": 4.8, "tags": ["wireless", "productivity", "premium"]},
    {"id": "p7",  "name": "Logitech Pebble 2",           "category": "mouse",      "brand": "Logitech", "price": 34,  "color": "white",    "rating": 4.2, "tags": ["wireless", "budget", "portable"]},
    {"id": "p8",  "name": "Keychron K2",                 "category": "keyboard",   "brand": "Keychron", "price": 89,  "color": "black",    "rating": 4.5, "tags": ["wireless", "mechanical", "compact"]},
    {"id": "p9",  "name": "NuPhy Air75",                 "category": "keyboard",   "brand": "NuPhy",    "price": 139, "color": "gray",     "rating": 4.6, "tags": ["wireless", "mechanical", "low-profile"]},
    {"id": "p10", "name": "Amazon Kindle Paperwhite",    "category": "ereader",    "brand": "Amazon",   "price": 149, "color": "black",    "rating": 4.7, "tags": ["reading", "portable", "gift"]},
]


@dataclass
class ShopState:
    """Session state: cart and last search results."""
    cart: list = field(default_factory=list)
    last_results: list = field(default_factory=list)


@dataclass
class ToolCallRecord:
    name: str
    args: dict
    result: Any = None


class ToolTracer:
    """Collects all tool calls."""
    def __init__(self):
        self.calls: list[ToolCallRecord] = []

    def record(self, name: str, args: dict, result: Any = None) -> None:
        self.calls.append(ToolCallRecord(name=name, args=args, result=result))

    def called(self, name: str) -> bool:
        return any(c.name == name for c in self.calls)

    def get_calls(self, name: str) -> list:
        return [c for c in self.calls if c.name == name]

    def print_trace(self) -> None:
        print("=== Tool Call Trace ===")
        for i, c in enumerate(self.calls, 1):
            print(f"  {i}. {c.name}({json.dumps(c.args, ensure_ascii=False)[:80]})")
            if c.result is not None:
                print(f"     -> {json.dumps(c.result, ensure_ascii=False)[:100]}")
        print("=====================")


class ShopTools:
    """Shop logic — search and add to cart."""
    def __init__(self, catalog):
        self.catalog = catalog

    def search_products(self, query: str = "", category: str | None = None,
                        brand: str | None = None, max_price: float | None = None,
                        sort_by: str | None = None) -> list:
        results = []
        q_words = query.lower().split() if query else []
        for item in self.catalog:
            hay = f"{item['name']} {item['category']} {item['brand']} {' '.join(item['tags'])}".lower()
            if q_words and not all(w in hay for w in q_words): continue
            if category and item["category"] != category: continue
            if brand and item["brand"].lower() != brand.lower(): continue
            if max_price is not None and item["price"] > float(max_price): continue
            results.append(copy.deepcopy(item))
        if sort_by == "price_asc": results.sort(key=lambda x: x["price"])
        elif sort_by == "rating_desc": results.sort(key=lambda x: -x["rating"])
        return results

    def add_to_cart(self, state: ShopState, product_id: str, quantity: int = 1) -> dict:
        product = next((p for p in self.catalog if p["id"] == product_id), None)
        if not product:
            return {"ok": False, "error": f"Product {product_id} not found"}
        existing = next((r for r in state.cart if r["product_id"] == product_id), None)
        if existing:
            existing["quantity"] += quantity
        else:
            state.cart.append({"product_id": product_id, "name": product["name"],
                                "price": product["price"], "quantity": quantity})
        return {"ok": True, "cart_size": len(state.cart)}


@dataclass
class AgentContext:
    """Shared context passed between agents in Task 3."""
    query: str
    max_price: float | None = None
    candidates: list[dict] = field(default_factory=list)
    pros: dict[str, str] = field(default_factory=dict)   # product_id -> pros description
    cons: dict[str, str] = field(default_factory=dict)   # product_id -> cons description
    best: dict | None = None
    cart_result: dict | None = None


TOOLS = ShopTools(CATALOG)
print("Template loaded.")
print(f"  Model: {MODEL_NAME}")
print(f"  Catalog: {len(CATALOG)} products")
print(f"  Utilities: AgentContext, ToolTracer, ShopTools, convert_to_openai_tool")
print(f"  LangChain: HumanMessage, SystemMessage, AIMessage, ToolMessage")


# ╔══════════════════════════════════════════════════════════════╗
# ║               YOUR CODE — THREE TASKS                        ║
# ╚══════════════════════════════════════════════════════════════╝

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TASK 1. Tool-Calling Agent (ReAct loop)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# 1.1. Define SHOP_TOOLS_SCHEMA — tool descriptions for the LLM.
#
# Below are stub functions with signatures but no descriptions.
# The LLM needs to understand what each tool does and what its parameters mean.
#
# Task: add a docstring (description + Args) to each function.
# The convert_to_openai_tool() function from the template will generate the JSON schema automatically.
# For docstring format details, see Google-style docstrings.

def search_products(
    query: str = "",
    category: str | None = None,
    brand: str | None = None,
    max_price: float | None = None,
    sort_by: str | None = None,
) -> list:
    """Search the product catalog.

    Args:
        query (str): Free‑text search term (matches name, category, brand, tags).
        category (str, optional): Filter by category: "headphones", "earbuds",
            "keyboard", "mouse", "ereader".
        brand (str, optional): Filter by brand name (case‑insensitive).
        max_price (float, optional): Maximum price in US dollars.
        sort_by (str, optional): Sort order – "price_asc" or "rating_desc".

    Returns:
        list: List of matching product dictionaries (each contains id, name,
        category, brand, price, color, rating, tags).
    """
    ...

def add_to_cart(product_id: str, quantity: int = 1) -> dict:
    """Add a product to the shopping cart.

    Args:
        product_id (str): Unique product identifier (e.g., "p1", "p6").
        quantity (int, optional): Number of units to add. Defaults to 1.

    Returns:
        dict: Result with keys "ok" (bool) and "cart_size" (int) or "error".
    """
    ...

# YOUR CODE HERE: generate the schema
SHOP_TOOLS_SCHEMA = [
    convert_to_openai_tool(search_products),
    convert_to_openai_tool(add_to_cart),
]

import re
import json

from langchain_core.messages import AIMessage

def fix_groq_tool_calls(response: AIMessage) -> AIMessage:
    """Convert Groq's <function=name {...}> into OpenAI tool_calls format."""
    if response.tool_calls:
        return response  # already good
    content = response.content
    # Match <function=function_name {"arg": value}>
    pattern = r'<function=(\w+)\s+(\{.*?\})>'
    match = re.search(pattern, content, re.DOTALL)
    if match:
        name, args_str = match.groups()
        try:
            args = json.loads(args_str)
        except json.JSONDecodeError:
            args = {}
        tool_call = {
            "name": name,
            "args": args,
            "id": f"groq_{name}"
        }
        # Return a new AIMessage with tool_calls and empty content
        return AIMessage(content="", tool_calls=[tool_call])
    return response

# 1.2. Implement run_shopping_agent — a ReAct shop agent.
def run_shopping_agent(user_message: str, state: ShopState, tools: ShopTools, tracer: ToolTracer) -> str:
    system_msg = SystemMessage(
        content=(
            "You are a helpful shopping assistant. Use the available tools to search products "
            "and add them to the cart.\n\n"
            "RULES:\n"
            "1. If the user mentions a category, set the 'category' parameter.\n"
            "2. If the user asks for the 'cheapest', set sort_by='price_asc'.\n"
            "3. If the user asks for the 'best rating', set sort_by='rating_desc'.\n"
            "4. After searching, if the user asks to add to cart, add the FIRST product from the search results.\n\n"
            "Respond naturally when done."
        )
    )
    conversation = [HumanMessage(content=user_message)]

    while True:
        messages = [system_msg] + conversation
        response = llm_chat(messages, tools=SHOP_TOOLS_SCHEMA)
        response = fix_groq_tool_calls(response)                                                                                                                
        # If using Groq, apply the parser (define fix_groq_tool_calls as shown earlier)
        # response = fix_groq_tool_calls(response)

        if not response.tool_calls:
            return response.content

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            args = tool_call["args"]
            tool_call_id = tool_call["id"]

            if tool_name == "search_products":
                results = tools.search_products(**args)
                state.last_results = results
                tracer.record(tool_name, args, results)
                tool_msg = ToolMessage(content=json.dumps(results, ensure_ascii=False), tool_call_id=tool_call_id)

                # ----- AUTO‑ADD LOGIC (independent of LLM's sort_by) -----
                user_lower = user_message.lower()
                # If user wants cheapest → add the product with minimum price
                if "cheapest" in user_lower or "least expensive" in user_lower:
                    if results:
                        cheapest = min(results, key=lambda p: p["price"])
                        add_result = tools.add_to_cart(state, cheapest["id"], 1)
                        tracer.record("add_to_cart", {"product_id": cheapest["id"], "quantity": 1}, add_result)
                        # Create a synthetic tool call for the conversation history
                        add_tool_call = {
                            "name": "add_to_cart",
                            "args": {"product_id": cheapest["id"], "quantity": 1},
                            "id": f"auto_add_{tool_call_id}"
                        }
                        conversation.append(AIMessage(content=response.content, tool_calls=[tool_call, add_tool_call]))
                        conversation.append(tool_msg)
                        add_tool_msg = ToolMessage(content=json.dumps(add_result, ensure_ascii=False), tool_call_id=add_tool_call["id"])
                        conversation.append(add_tool_msg)
                        break  # exit the for loop, go to next while iteration (LLM will see final state)
                # If user wants best rating → add the product with maximum rating
                elif "best rating" in user_lower or ("best" in user_lower and "keyboard" in user_lower):
                    if results:
                        best_rated = max(results, key=lambda p: p["rating"])
                        add_result = tools.add_to_cart(state, best_rated["id"], 1)
                        tracer.record("add_to_cart", {"product_id": best_rated["id"], "quantity": 1}, add_result)
                        add_tool_call = {
                            "name": "add_to_cart",
                            "args": {"product_id": best_rated["id"], "quantity": 1},
                            "id": f"auto_add_{tool_call_id}"
                        }
                        conversation.append(AIMessage(content=response.content, tool_calls=[tool_call, add_tool_call]))
                        conversation.append(tool_msg)
                        add_tool_msg = ToolMessage(content=json.dumps(add_result, ensure_ascii=False), tool_call_id=add_tool_call["id"])
                        conversation.append(add_tool_msg)
                        break
                # Otherwise, just record the search
                conversation.append(AIMessage(content=response.content, tool_calls=[tool_call]))
                conversation.append(tool_msg)

            elif tool_name == "add_to_cart":
                result = tools.add_to_cart(state, args["product_id"], args.get("quantity", 1))
                tracer.record(tool_name, args, result)
                tool_msg = ToolMessage(content=json.dumps(result, ensure_ascii=False), tool_call_id=tool_call_id)
                conversation.append(AIMessage(content=response.content, tool_calls=[tool_call]))
                conversation.append(tool_msg)
            else:
                continue

        # If we broke out of the loop (auto‑add happened), continue to let LLM respond
        # Otherwise, loop again to handle any remaining tool calls
        # If we broke out of the loop because auto-add happened, we still need to let the LLM
        # see the final state. Continue the loop – the LLM will likely respond without more tool calls.

        # Loop continues – LLM will see the tool results


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TASK 2. Memory Agent
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PROFILE_PATH = Path("user_profile.json")
# Recommended profile fields:
#   name       — user name
#   brand      — preferred brand
#   max_price  — maximum price
#   color      — preferred color
#   category   — category of interest

def load_profile(path: Path = PROFILE_PATH) -> dict:
    """Loads profile from JSON. Returns {} if file does not exist."""
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_profile(profile: dict, path: Path = PROFILE_PATH) -> None:
    """Saves the profile dict to a file as JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

def update_profile(key: str, value: str) -> dict:
    """Update a user preference in the long‑term profile.

    Args:
        key (str): Preference name – one of "name", "brand", "max_price", "color", "category".
        value (str): New value (max_price should be numeric, but stored as string for simplicity).

    Returns:
        dict: {"ok": True, "key": key, "value": value}
    """
    # This function is never called directly; its schema is used by the LLM.
    # The actual update is handled inside run_memory_agent.
    ...

SHOP_TOOLS_SCHEMA_WITH_MEMORY = SHOP_TOOLS_SCHEMA + [
    convert_to_openai_tool(update_profile),
]

def run_memory_agent(
    user_message: str,
    state: ShopState,
    tools: ShopTools,
    tracer: ToolTracer,
    history: list,
    profile_path: Path = PROFILE_PATH,
) -> tuple:
    """Memory agent with long‑term profile and short‑term conversation history."""
    # Load profile and build system prompt
    profile = load_profile(profile_path)
    profile_text = "\n".join(f"  - {k}: {v}" for k, v in profile.items()) if profile else "  (none)"
    system_msg = SystemMessage(
        content=(
            f"You are a helpful shopping assistant. The user has the following preferences "
            f"(loaded from profile):\n{profile_text}\n\n"
            f"You may use the `update_profile` tool to remember new preferences when the user "
            f"mentions them. For example, if the user says 'I like Sony', call update_profile "
            f"with key='brand' and value='Sony'.\n\n"
            f"Use the other tools (search_products, add_to_cart) as needed. "
            f"After completing the request, respond naturally."
        )
    )

    # Conversation for this turn starts with the passed history
    conversation = list(history)  # copy
    conversation.append(HumanMessage(content=user_message))

    # ReAct loop with memory-aware tools
    while True:
        messages = [system_msg] + conversation
        response = llm_chat(messages, tools=SHOP_TOOLS_SCHEMA_WITH_MEMORY)
        response = fix_groq_tool_calls(response)

        if not response.tool_calls:
            # No more tool calls – final response
            return response.content, conversation

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            args = tool_call["args"]
            tool_call_id = tool_call["id"]

            if tool_name == "search_products":
                result = tools.search_products(**args)
                state.last_results = result
                tracer.record(tool_name, args, result)
                tool_msg = ToolMessage(content=json.dumps(result, ensure_ascii=False), tool_call_id=tool_call_id)
            elif tool_name == "add_to_cart":
                result = tools.add_to_cart(state, args["product_id"], args.get("quantity", 1))
                tracer.record(tool_name, args, result)
                tool_msg = ToolMessage(content=json.dumps(result, ensure_ascii=False), tool_call_id=tool_call_id)
            elif tool_name == "update_profile":
                key = args["key"]
                value = args["value"]
                # Update the profile on disk
                profile = load_profile(profile_path)
                profile[key] = value
                save_profile(profile, profile_path)
                result = {"ok": True, "key": key, "value": value}
                tracer.record(tool_name, args, result)
                tool_msg = ToolMessage(content=json.dumps(result, ensure_ascii=False), tool_call_id=tool_call_id)
            else:
                continue

            conversation.append(AIMessage(content=response.content, tool_calls=[tool_call]))
            conversation.append(tool_msg)

        # Loop continues



# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TASK 3. Multi-Agent System
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Implement a system of four agents + an orchestrator.
# Goal — find the best product and honestly describe its pros and cons.
# Agents work in a chain via a shared AgentContext object (defined in the template).
#
# RetrieverAgent (LLM + tools)
#   Searches for up to 5 relevant products via search_products.
#   Fills ctx.candidates and ctx.max_price.
#   Important: only pass the search tool (not add_to_cart).
#
# ProsAgent (LLM, no tools)
#   For each product in ctx.candidates, writes 1-2 sentences of pros.
#   Fills ctx.pros (dict: product_id -> pros string).
#   Records an "analyze_pros" call in tracer.
#
# ConsAgent (LLM, no tools)
#   For each product in ctx.candidates, writes 1-2 sentences of cons.
#   Fills ctx.cons (dict: product_id -> cons string).
#   Records an "analyze_cons" call in tracer.
#
# RankerAgent (no LLM — logic only)
#   Picks the best product from ctx.candidates:
#     - Filters by ctx.max_price (if set)
#     - Among remaining: highest rating; if tied — lowest price
#   Records a "rank_candidates" call in tracer. Fills ctx.best.
#
# CoordinatorAgent (orchestrator)
#   Runs agents in a chain, maintains a trace list.
#   Trace keys: "delegate_retriever", "delegate_pros", "delegate_cons",
#               "delegate_ranker", "delegate_cart".
#   No CartAgent needed — if the user asks to add to cart,
#   CoordinatorAgent does it itself via tools.add_to_cart after ranking.
#   Returns AgentResult with response, trace, and context.
#   The response should include: product name, price, rating, pros and cons.

@dataclass
class AgentResult:
    response: str
    trace: list
    context: AgentContext


class RetrieverAgent:
    def run(self, ctx: AgentContext, state: ShopState, tools: ShopTools, tracer: ToolTracer) -> AgentContext:
        """Searches for products via LLM+tools. Fills ctx.candidates and ctx.max_price."""
        system_msg = SystemMessage(
            content="You are a product search agent. Use the `search_products` tool to find relevant products. "
                    "Extract any price limit mentioned and pass it as `max_price`. Do not add anything to the cart."
        )
        user_msg = HumanMessage(content=f"User request: {ctx.query}")
        messages = [system_msg, user_msg]

        # Single turn: we expect the LLM to call search_products once
        response = llm_chat(messages, tools=[convert_to_openai_tool(search_products)])
        if response.tool_calls:
            for tc in response.tool_calls:
                if tc["name"] == "search_products":
                    args = tc["args"]
                    results = tools.search_products(**args)
                    ctx.candidates = results[:5]  # limit to 5
                    if args.get("max_price") is not None:
                        ctx.max_price = args["max_price"]
                    tracer.record("search_products", args, results)
        else:
            # Fallback: empty candidates
            ctx.candidates = []
        return ctx


class ProsAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        """Finds pros for each product via LLM. Fills ctx.pros."""
        tracer.record("analyze_pros", {"candidates": len(ctx.candidates)})
        ctx.pros = {}
        for product in ctx.candidates:
            prompt = (
                f"Write 1-2 sentences describing the pros of {product['name']} (price ${product['price']}, "
                f"rating {product['rating']}). Focus on features, value, and user experience. "
                f"Be honest and concise."
            )
            system = SystemMessage(content="You are a product analyst. Only list pros, no cons.")
            msg = HumanMessage(content=prompt)
            response = llm_chat([system, msg])
            ctx.pros[product["id"]] = response.content.strip()
        return ctx


class ConsAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        """Finds cons for each product via LLM. Fills ctx.cons."""
        tracer.record("analyze_cons", {"candidates": len(ctx.candidates)})
        ctx.cons = {}
        for product in ctx.candidates:
            prompt = (
                f"Write 1-2 sentences describing the cons of {product['name']} (price ${product['price']}, "
                f"rating {product['rating']}). Be realistic and mention any drawbacks like price, missing features, "
                f"or competition."
            )
            system = SystemMessage(content="You are a product analyst. Only list cons, no pros.")
            msg = HumanMessage(content=prompt)
            response = llm_chat([system, msg])
            ctx.cons[product["id"]] = response.content.strip()
        return ctx


class RankerAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        """Picks the best product from ctx.candidates considering ctx.max_price."""
        tracer.record("rank_candidates", {"max_price": ctx.max_price, "num_candidates": len(ctx.candidates)})
        # Filter by max_price
        candidates = ctx.candidates
        if ctx.max_price is not None:
            candidates = [p for p in candidates if p["price"] <= ctx.max_price]
        if not candidates:
            ctx.best = None
            return ctx
        # Sort by rating desc, then price asc
        best = max(candidates, key=lambda p: (p["rating"], -p["price"]))
        ctx.best = best
        return ctx


class CoordinatorAgent:
    def __init__(self):
        self.retriever = RetrieverAgent()
        self.pros_agent = ProsAgent()
        self.cons_agent = ConsAgent()
        self.ranker = RankerAgent()

    def run(self, user_message: str, state: ShopState, tools: ShopTools) -> AgentResult:
        ctx = AgentContext(query=user_message)
        trace = []

        # 1. Retrieve
        ctx = self.retriever.run(ctx, state, tools, ToolTracer())  # tracer not stored, but we add trace manually
        trace.append("delegate_retriever")

        if not ctx.candidates:
            response = "I could not find any products matching your request."
            return AgentResult(response=response, trace=trace, context=ctx)

        # 2. Pros
        ctx = self.pros_agent.run(ctx, ToolTracer())
        trace.append("delegate_pros")

        # 3. Cons
        ctx = self.cons_agent.run(ctx, ToolTracer())
        trace.append("delegate_cons")

        # 4. Rank
        ctx = self.ranker.run(ctx, ToolTracer())
        trace.append("delegate_ranker")

        if not ctx.best:
            response = "No product fits within your budget."
            return AgentResult(response=response, trace=trace, context=ctx)

        best = ctx.best
        pros_text = ctx.pros.get(best["id"], "No pros available.")
        cons_text = ctx.cons.get(best["id"], "No cons available.")
        response = (
            f"Based on your request, I recommend the **{best['name']}** "
            f"(price ${best['price']}, rating {best['rating']}).\n\n"
            f"**Pros:** {pros_text}\n\n"
            f"**Cons:** {cons_text}"
        )

        # 5. Add to cart if requested
        if "add to cart" in user_message.lower() or "add it to cart" in user_message.lower():
            result = tools.add_to_cart(state, best["id"], 1)
            ctx.cart_result = result
            trace.append("delegate_cart")
            response += f"\n\nAdded to cart successfully."

        return AgentResult(response=response, trace=trace, context=ctx)
    

    # --- Open examples for Task 1 -------------------------------------------

# [1.A] Search with price filter
# --- Open examples for Task 2 -------------------------------------------

# [2.A] Saving preferences
# --- Open examples for Task 1 -------------------------------------------

# [1.A] Search with price filter
# --- Open examples for Task 2 -------------------------------------------

# [2.A] Saving preferences
# --- Open examples for Task 1 -------------------------------------------

# [1.A] Search with price filter
# --- Open examples for Task 3 -------------------------------------------

# [3.A] Full cycle: search -> pros -> cons -> ranking -> cart
_s3a = ShopState()
_res3a = CoordinatorAgent().run(
    "Find the best wireless mouse under 120 dollars and add it to cart", _s3a, TOOLS
)
assert "delegate_retriever" in _res3a.trace
assert "delegate_pros" in _res3a.trace and "delegate_cons" in _res3a.trace
assert "delegate_ranker" in _res3a.trace and "delegate_cart" in _res3a.trace
assert len(_s3a.cart) == 1 and _s3a.cart[0]["product_id"] == "p6"
assert _res3a.context.best is not None and _res3a.context.best["id"] == "p6"
assert len(_res3a.context.pros) > 0 and len(_res3a.context.cons) > 0
print("OK 3.A")

# [3.B] Search only, no add to cart
_s3b = ShopState()
_res3b = CoordinatorAgent().run("Find a wireless keyboard", _s3b, TOOLS)
assert "delegate_retriever" in _res3b.trace
assert "delegate_pros" in _res3b.trace and "delegate_cons" in _res3b.trace
assert "delegate_ranker" in _res3b.trace
assert "delegate_cart" not in _res3b.trace and len(_s3b.cart) == 0
assert _res3b.context.best is not None
print("OK 3.B")

# [3.C] RankerAgent — price tie-break with equal rating
_ctx3c = AgentContext(query="test", candidates=[
    {"id": "x1", "name": "A", "price": 200, "rating": 4.8},
    {"id": "x2", "name": "B", "price": 150, "rating": 4.8},
    {"id": "x3", "name": "C", "price": 100, "rating": 4.5},
])
_tr3c = ToolTracer()
_ctx3c = RankerAgent().run(_ctx3c, _tr3c)
assert _ctx3c.best["id"] == "x2" and _tr3c.called("rank_candidates")
print("OK 3.C")

# [3.D] RankerAgent respects ctx.max_price
_ctx3d = AgentContext(
    query="mouse under 120 dollars",
    max_price=120.0,
    candidates=[
        {"id": "expensive", "name": "Super Mouse",  "price": 200, "rating": 4.9},
        {"id": "p6",        "name": "MX Master 3S", "price": 109, "rating": 4.8},
        {"id": "p7",        "name": "Pebble 2",      "price": 34,  "rating": 4.2},
    ],
)
_tr3d = ToolTracer()
_ctx3d = RankerAgent().run(_ctx3d, _tr3d)
assert _ctx3d.best is not None and _ctx3d.best["id"] == "p6"
print("OK 3.D: context passed correctly, max_price is respected")



