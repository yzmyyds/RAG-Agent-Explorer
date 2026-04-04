import os
from mcp.server.fastmcp import FastMCP
import requests

mcp=FastMCP("qwen_finance_mcp")

@mcp.tool()
def get_amap_weather(city_code: str = "110000") -> str:
    """
    通过高德地图 API 获取实时天气。
    参数 city_code: 城市 adcode（例如：北京 110000, 上海 310000, 赫尔辛基暂不支持需国内城市）。
    默认值为北京。
    """
    key = "e23b94b0327eaaadbd2ac31098f24b5e"
    url = f"https://restapi.amap.com/v3/weather/weatherInfo?city={city_code}&key={key}"
    
    try:
        response = requests.get(url, timeout=5)
        data = response.json()
        
        if data["status"] == "1" and data["lives"]:
            info = data["lives"][0]
            return (f"📊 {info['city']} 实时天气汇报：\n"
                    f"天气：{info['weather']}\n"
                    f"气温：{info['temperature']}°C\n"
                    f"风向：{info['winddirection']}风（{info['windpower']}级）\n"
                    f"湿度：{info['humidity']}%")
        else:
            return f"查询失败：{data.get('info', '未知错误')}"
    except Exception as e:
        return f"高德 API 请求异常: {str(e)}"

# --- 工具 2: 本地金融新闻检索 (你的 RAG 升级) ---
@mcp.tool()
def search_local_financial_news(query: str) -> str:
    """
    查询本地金融数据库（Finnish PhraseBank）。
    当用户询问关于芬兰公司表现、裁员、净销售额等历史数据时调用。
    """
    try:
        # 导入你之前的检索逻辑
        from src.retriever import load_local_retriever
        
        # 加载索引并检索
        r = load_local_retriever()
        # 注意：这里使用 invoke 是为了适配你最新的 LangChain 环境
        docs = r.invoke(query)
        
        if not docs:
            return "在本地库中未找到相关金融新闻。"
            
        # 格式化输出给大模型
        context = "\n---\n".join([d.page_content for d in docs])
        return f"找到以下相关参考资料：\n{context}"
    except Exception as e:
        return f"本地检索出错: {str(e)}"

if __name__ == "__main__":
    mcp.run()