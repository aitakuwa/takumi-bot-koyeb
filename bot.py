import discord
import google.generativeai as genai
import os
from dotenv import load_dotenv
import asyncio
from collections import defaultdict
from janome.tokenizer import Tokenizer

# --- 1. 初期設定 (Gemini用に変更) ---
load_dotenv()

# APIキーとトークンを環境変数から取得
GEMINI_API_KEYS = [key for key in [os.getenv('GEMINI_API_KEY1'), os.getenv('GEMINI_API_KEY2')] if key]
DISCORD_TOKEN = os.getenv('DISCORD_TOKEN')
current_key_index = 0

if not GEMINI_API_KEYS or not DISCORD_TOKEN:
    print("エラー: DISCORD_TOKEN または GEMINI_API_KEY が設定されていません。")
    exit()

# Geminiクライアントの初期化
try:
    genai.configure(api_key=GEMINI_API_KEYS[current_key_index])
    gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')
    print(f"Gemini APIをキーインデックス {current_key_index} で初期化しました。")
except Exception as e:
    print(f"Gemini APIの初期化に失敗しました: {e}")
    exit()

# Discordクライアントの設定
intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)

# グローバル変数
MENTION_REQUIRED = True
knowledge_base = []
keyword_index = defaultdict(list)
tokenizer = Tokenizer()

# --- 2. 「キーワード検索RAG」関連の関数 (変更なし) ---

def build_keyword_index():
    """ ボット起動時に knowledge.txt からキーワード索引をメモリ上に作成する """
    global knowledge_base, keyword_index
    try:
        with open('knowledge.txt', 'r', encoding='utf-8') as f:
            knowledge_base = [line.strip() for line in f if line.strip()]
        
        for i, text in enumerate(knowledge_base):
            tokens = tokenizer.tokenize(text)
            for token in tokens:
                pos = token.part_of_speech.split(',')[0]
                if pos in ['名詞', '動詞', '形容詞']:
                    keyword_index[token.base_form].append(i)
        
        print(f"✅ キーワード索引の作成完了。{len(knowledge_base)}件の知識をロードしました。")
    except FileNotFoundError:
        print("❌ knowledge.txt が見つかりません。")
    except Exception as e:
        print(f"❌ 索引の作成中にエラーが発生しました: {e}")

def search_knowledge(query, top_k=5):
    """ ユーザーの質問文に一致するキーワードを持つ知識を、関連度順に取得する """
    if not keyword_index: return []
    query_keywords = {
        token.base_form for token in tokenizer.tokenize(query)
        if token.part_of_speech.split(',')[0] in ['名詞', '動詞', '形容詞']
    }
    if not query_keywords: return []
    scores = defaultdict(int)
    for keyword in query_keywords:
        if keyword in keyword_index:
            for doc_id in keyword_index[keyword]:
                scores[doc_id] += 1
    sorted_ids = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)[:top_k]
    return [knowledge_base[id] for id in sorted_ids]

# --- 3. Discordボット本体 (Gemini用に変更) ---

TAKUMI_CORE_PROMPT = """
あなたは「拓海」です。返事は常に短く、5字～20文字程度にしてください。
ユーザーの発言を繰り返さず、素っ気ない態度で、拓海として自然に応答してください。
以下の参考情報は、あなたの知識の中から、今の会話に最も関連性の高いものです。これを元に、ユーザーの質問に答えてください。
"""

async def generate_response(prompt, channel):
    """ 応答を生成するメイン関数 (Gemini API版) """
    global gemini_model, current_key_index

    # 1. キーワード検索で関連知識を取得
    relevant_knowledge = search_knowledge(prompt)
    
    # 2. 履歴と知識を元にプロンプトを組み立てる
    knowledge_prompt = "\n".join([f"- {fact}" for fact in relevant_knowledge])
    
    history = await channel.history(limit=8).flatten()
    history.reverse()
    
    history_str = ""
    for msg in history:
        speaker = "拓海" if msg.author == client.user else msg.author.display_name
        history_str += f"{speaker}: {msg.content}\n"

    final_prompt = f"""{TAKUMI_CORE_PROMPT}

# 参考情報
{knowledge_prompt}

# 最近の会話履歴
{history_str}
ユーザー: 「{prompt}」

拓海としての次の返信:"""

    try:
        # 3. 応答を生成
        response = await gemini_model.generate_content_async(final_prompt)
        return response.text.strip()
    except Exception as e:
        print(f"Gemini APIエラー: {e}")
        # APIキーの切り替え処理
        if "quota" in str(e).lower() and len(GEMINI_API_KEYS) > 1:
            current_key_index = (current_key_index + 1) % len(GEMINI_API_KEYS)
            print(f"APIキーを切り替え: index {current_key_index}")
            try:
                genai.configure(api_key=GEMINI_API_KEYS[current_key_index])
                gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')
                print("Geminiクライアントを新しいキーで再初期化しました。")
                return "ごめん、キー切り替えた。もっかい言って"
            except Exception as e2:
                print(f"APIキー切り替え後の初期化に失敗: {e2}")
                return "キー切り替え失敗したわ..."
        return "ごめん、ちょっと考え中..."

@client.event
async def on_ready():
    print(f'Logged in as {client.user}')
    print("---")
    build_keyword_index()

@client.event
async def on_message(message):
    if message.author == client.user:
        return

    if message.content == '!taku_toggle_mention':
        global MENTION_REQUIRED
        MENTION_REQUIRED = not MENTION_REQUIRED
        status = "必須" if MENTION_REQUIRED else "不要"
        await message.channel.send(f"ボットの返信にメンションが**{status}**になりました。")
        return

    should_respond = (not MENTION_REQUIRED) or client.user.mentioned_in(message)
    if should_respond:
        prompt = message.content.replace(f'<@!{client.user.id}>', '').replace(f'<@{client.user.id}>', '').strip()
        if not prompt: return
        
        async with message.channel.typing():
            response = await generate_response(prompt, message.channel)
            await message.channel.send(response)

# --- 4. 起動 ---
if __name__ == "__main__":
    client.run(DISCORD_TOKEN)