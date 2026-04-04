import asyncio
import json
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv() 

api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise ValueError("❌ 错误：未在 .env 文件中找到 DASHSCOPE_API_KEY")

server_params=StdioServerParameters(
    command="/Users/zimin/opt/miniconda3/envs/a2_env/bin/python",
    args=["/Users/zimin/Develop/VScode_Project/RAG-Agent-Explorer/src/mcp_server.py"],
    env={
        "DASHSCOPE_API_KEY": api_key,
        "PYTHONPATH": "/Users/zimin/Develop/VScode_Project/RAG-Agent-Explorer"
    }
)

qwen=OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

async def main():
    print("🚀 正在启动 MCP Server 并建立连接...")
    
    # 【核心步骤 A】: 启动并连接到你的 Python 脚本 (Stdio 通信)
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # 必须先执行 initialize，双方才能握手成功
            await session.initialize()
            
            # 【核心步骤 B】: 获取 Server 提供的工具列表
            tools_resp = await session.list_tools()
            available_tools = []
            for tool in tools_resp.tools:
                # 转换成 Qwen/OpenAI 认识的 Function 格式
                available_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema
                    }
                })
            print(f"📦 已发现工具: {[t['function']['name'] for t in available_tools]}")

            # 【核心步骤 C】: 模拟用户提问
            user_query = "明天我准备去北京放风筝，你觉得合适吗？"
            print(f"\n👤 用户提问: {user_query}")

            # 第一次调用 Qwen：把问题和“工具说明书”一起发过去
            response = qwen.chat.completions.create(
                model="qwen-plus",
                messages=[{"role": "user", "content": user_query}],
                tools=available_tools
            )

            # 【核心步骤 D】: 处理 Qwen 的“决策”
            message = response.choices[0].message
            if message.tool_calls:
                assistant_msg_dict = message.model_dump()
    
                # 构造干净的上下文列表
                messages = [
                    {"role": "user", "content": user_query},
                    assistant_msg_dict  # 此时它是一个包含 tool_calls 的纯字典
                ]

                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    
                    print(f"🤖 Qwen 决定使用工具: {tool_name}, 参数: {tool_args}")

                    # 【核心步骤 E】: 真正执行你本地的 Python 函数
                    result = await session.call_tool(tool_name, arguments=tool_args)
                    print(f"🛠️ 工具返回结果: {result.content}")

                    # (进阶：如果你想让 Qwen 总结结果，这里需要把 result 传回给 Qwen 再次调用 chat.completions)
                    tool_message={
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": result.content[0].text if isinstance(result.content, list) else str(result.content)
                    }
                    messages.append(tool_message)
                # print("\n--- 🔍 正在检查发送给 Qwen 的最终上下文 ---")
                # for i, m in enumerate(messages):
                #     role = m.get("role")
                #     content_snippet = str(m.get("content"))[:50] if m.get("content") else "None"
                #     print(f"[{i}] Role: {role}")
    
                #     # 修改点：使用 .get() 访问字典内容
                #     if role == "assistant" and m.get("tool_calls"):
                #         # 这里改成 tc.get('id') 因为此时 tc 是 dict
                #         tool_ids = [tc.get('id') for tc in m['tool_calls']]
                #         print(f"    └─ 🛠️ 包含指令 ID: {tool_ids}")
    
                #     if role == "tool":
                #         print(f"    └─ ✅ 响应 ID: {m.get('tool_call_id')} | 内容: {content_snippet}...")
                # print("------------------------------------------\n")
                final_response = qwen.chat.completions.create(
                    model="qwen-plus",
                    messages=messages # 这里的 messages 已经变长了
                )

                print(f"🤖 Qwen 最终回复: {final_response.choices[0].message.content}")
            else:
                print(f"🤖 Qwen 回复: {message.content}")

if __name__ == "__main__":
    asyncio.run(main())