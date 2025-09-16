import discord
import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from collections import defaultdict
from collections_extended import dequedrop

# --- 1. 初期設定と環境変数 ---

# Discloudのダッシュボードで設定する環境変数を読み込む
DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not DISCORD_BOT_TOKEN or not GEMINI_API_KEY:
    print("❌ 環境変数 DISCORD_BOT_TOKEN と GEMINI_API_KEY を設定してください。")
    exit()

# Gemini APIクライアントの設定
genai.configure(api_key=GEMINI_API_KEY)

# --- 2. RAG関連の準備 ---

# 各データファイルのパス
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "takumi_db_local")
CONVERSATIONS_PATH = os.path.join(BASE_DIR, 'conversations.jsonl')
FACTS_PATH = os.path.join(BASE_DIR, 'facts.txt')
RELATIONSHIPS_PATH = os.path.join(BASE_DIR, 'relationships.json')
USER_MAPPING_PATH = os.path.join(BASE_DIR, 'user_mapping.json')
NICKNAMES_PATH = os.path.join(BASE_DIR, 'nicknames.json')

# 埋め込みモデルのロード（DiscloudではCPUで動作）
print("⏳ 埋め込みモデルをロード中...")
embedding_model = SentenceTransformer('intfloat/multilingual-e5-large', device='cpu')
print("✅ 埋め込みモデルのロード完了。")

# --- 3. データ読み込みと情報検索関数 ---

def load_all_data():
    """5種類のデータファイルを読み込む"""
    data = {}
    try:
        with open(CONVERSATIONS_PATH, 'r', encoding='utf-8') as f: data['conversations'] = [json.loads(line) for line in f]
        with open(FACTS_PATH, 'r', encoding='utf-8') as f: data['facts'] = [line.strip() for line in f if line.strip()]
        with open(RELATIONSHIPS_PATH, 'r', encoding='utf-8') as f: data['relationships'] = json.load(f)
        with open(USER_MAPPING_PATH, 'r', encoding='utf-8') as f: data['user_mapping'] = json.load(f)
        with open(NICKNAMES_PATH, 'r', encoding='utf-8') as f: data['nicknames'] = json.load(f)
        print("✅ 全てのデータ（5ファイル）の読み込みに成功。")
        return data
    except Exception as e:
        print(f"❌ データの読み込み中にエラーが発生: {e}")
        return None

def find_mentioned_names(message, nickname_map):
    lower_message = message.lower()
    mentioned_names = {official_name for nickname, official_name in nickname_map.items() if nickname in lower_message}
    return list(mentioned_names)

def retrieve_context(collection, model, user_id, user_message, all_data):
    user_mapping, relationships, nickname_map = all_data['user_mapping'], all_data['relationships'], all_data['nicknames']
    speaker_name = user_mapping.get(str(user_id))
    if not speaker_name: return f"⚠️ ユーザーID {user_id} はマッピングに存在しません。", None
    
    query_embedding = model.encode(f"query: {user_message}", normalize_embeddings=True)
    results = collection.query(query_embeddings=[query_embedding.tolist()], n_results=6)
    retrieved_docs = results['documents'][0]
    
    context_str = "## 関連性の高い参考情報:\n" + "\n".join([f"- {doc}" for doc in retrieved_docs])
    
    mentioned_names = find_mentioned_names(user_message, nickname_map)
    relevant_characters = set(mentioned_names)
    relevant_characters.add(speaker_name)

    character_info_str = ""
    for name in relevant_characters:
        if info := relationships.get(name):
            if facts_to_add := info.get('facts', [])[:12]:
                character_info_str += f"\n## {name}に関する情報:\n" + "\n".join([f"- {fact}" for fact in facts_to_add])
    
    return context_str + character_info_str, speaker_name


# --- 4. 応答生成関数 (Gemini API利用) ---

generation_config = genai.GenerationConfig(
    temperature=0.8,
    top_p=0.95,
    max_output_tokens=30,
)
gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')

SYSTEM_PROMPT = """あなたは「拓海」という名の日本の大学生です。以下の絶対的なルールと参考情報に基づき、拓海になりきって応答を生成してください。
# 絶対的なルール
- 応答は常に日本語で、非常に短く、5字～20文字程度の簡潔なものにすること。
- 決して長文を話してはいけない。常に素っ気ない態度を維持すること。
- 分からないとか知らないとか言ってはいけない。何かしら答えること。
- 質問にはしっかり答え、わからない事には拓海らしい適当な、それらしい情報を答えること。
- たまに変なことや下ネタを言ったり言わなかったりすること。
- たまに質問で返したり返さなかったりすること。
- 一人称は「俺」。
- 相手を敬う言葉（「さん」、「くん」）や丁寧語は絶対に使わない。呼び捨てにすること。（ただし、「たどちゃん」のような呼び方は良い）
- 会話から、拓海に関する新たな情報が得られた場合は、それも考慮して応答すること。
- 拓海の口調や言動、口癖を真似して自然な会話すること。
- 質問に対しては、拓海として詳しく答えてください。
- メッセージを繰り返さずに直接返答すること。
"""

async def generate_takumi_response(context, chat_history, speaker_name, user_message):
    history_str = "\n".join(chat_history) if chat_history else "（会話履歴なし）"
    
    prompt = f"""{SYSTEM_PROMPT}
## 参考情報
{context}

## 最近の会話履歴
{history_str}
{speaker_name}: 「{user_message}」

拓海としての次の返信:"""

    try:
        response = await gemini_model.generate_content_async(prompt, generation_config=generation_config)
        return response.text.strip()
    except Exception as e:
        print(f"❌ Gemini APIでの応答生成中にエラー: {e}")
        return "..." # エラー時は無言の応答


# --- 5. Discordボットのメインクラス ---

class TakumiBotClient(discord.Client):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.all_data = load_all_data()
        self.chroma_client = chromadb.PersistentClient(path=DB_PATH)
        self.rag_collection = self.chroma_client.get_collection(name="takumi_rag_local_collection")
        # チャンネルごとに会話履歴を4件まで保持する
        self.chat_histories = defaultdict(lambda: dequedrop(maxlen=4))
        print("✅ ボットの初期化が完了しました。")

    async def on_ready(self):
        print(f'🤖 {self.user} としてログインしました。')
        print('---')

    async def on_message(self, message):
        # 自分自身のメッセージは無視
        if message.author == self.user:
            return
        
        # 登録されているユーザーからのメッセージか確認
        if str(message.author.id) not in self.all_data['user_mapping']:
            return

        # 1. コンテキストを取得
        context, speaker_name = retrieve_context(
            self.rag_collection, embedding_model, message.author.id, message.content, self.all_data
        )
        if not context or not speaker_name:
            return

        # 2. 会話履歴を取得
        history = list(self.chat_histories[message.channel.id])

        # 3. 応答を生成
        async with message.channel.typing(): # 「入力中...」と表示
            response_text = await generate_takumi_response(
                context, history, speaker_name, message.content
            )

        # 4. 応答を送信
        if response_text:
            await message.channel.send(response_text)
        
        # 5. 会話履歴を更新
        self.chat_histories[message.channel.id].append(f"{speaker_name}: {message.content}")
        if response_text:
            self.chat_histories[message.channel.id].append(f"拓海: {response_text}")

# --- 6. ボットの起動 ---
if __name__ == "__main__":
    intents = discord.Intents.default()
    intents.message_content = True
    client = TakumiBotClient(intents=intents)
    client.run(DISCORD_BOT_TOKEN)
