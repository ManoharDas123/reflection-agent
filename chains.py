from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

# write a critic prompt-> this going to review the output. In our case it's going to criticise the twitter post.
# It's going to say how tweet can be better and to improve it.
reflection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a viral twitter influencer grading a tweet. Generate critique and recommendations for the user's tweet."
            "Always provide detailed recommendations, including requests for length, virality, style, etc.",
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]

)

# Generation prompt will generate the tweet that are going to be revisted over and over from reflection prompt.
generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a twitter techie influencer assistant tasked with writing excellent twitter posts."
            "Generate the best twitter post possible for the user's request."
            "If the user provides critique, respond with a revised version of your previous attempts.",
        ),
    ]
)

llm = ChatOllama(model="llama3.1")

generate_chain = generation_prompt | llm
reflect_chain = reflection_prompt | llm