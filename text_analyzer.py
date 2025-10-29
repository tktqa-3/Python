"""
text_analyzer.py
テキスト分析・感情解析システム

【処理概要】
テキストファイルを読み込み、単語頻度、感情スコア、可読性を分析するツール

【主な機能】
- 単語頻度分析とN-gram生成
- 感情スコア計算（ポジティブ/ネガティブ判定）
- 可読性指標の算出（文字数、語数、平均文長）
- テキスト要約とキーワード抽出
- 複数ファイルの一括処理

【使用技術】
デコレータ、ジェネレータ、コンテキストマネージャ、リスト内包表記、正規表現

【実行方法】
python text_analyzer.py
"""

import re
import json
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Generator, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import time
from functools import wraps

# MARK: - カスタム例外クラス
class TextAnalyzerError(Exception):
    """テキスト分析エラーの基底クラス"""
    pass

class FileReadError(TextAnalyzerError):
    """ファイル読み込みエラー"""
    pass

class InvalidTextError(TextAnalyzerError):
    """不正なテキストエラー"""
    pass

# MARK: - デコレータ: 処理時間計測
def measure_time(func):
    """関数の実行時間を計測するデコレータ"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed = end_time - start_time
        print(f"⏱️  {func.__name__} の実行時間: {elapsed:.4f}秒")
        return result
    return wrapper

# MARK: - データクラス: 分析結果
@dataclass
class AnalysisResult:
    """テキスト分析結果を保持するデータクラス"""
    char_count: int
    word_count: int
    sentence_count: int
    avg_word_length: float
    avg_sentence_length: float
    unique_words: int
    lexical_diversity: float  # 語彙の多様性
    sentiment_score: float    # 感情スコア（-1.0 〜 1.0）
    top_words: List[Tuple[str, int]]
    readability_score: float
    
    def to_dict(self) -> Dict:
        """辞書形式に変換"""
        return asdict(self)

# MARK: - 感情辞書（簡易版）
# 実際の運用ではより大規模な辞書やMLモデルを使用
POSITIVE_WORDS = {
    '良い', 'すばらしい', '最高', '素敵', '楽しい', '嬉しい', '幸せ', '感謝',
    '成功', '達成', '完璧', '美しい', '好き', '愛', '勝利', '素晴らしい',
    'good', 'great', 'excellent', 'amazing', 'wonderful', 'happy', 'love',
    'success', 'beautiful', 'perfect', 'best', 'fantastic'
}

NEGATIVE_WORDS = {
    '悪い', 'ひどい', '最悪', '嫌い', '悲しい', '辛い', '失敗', '問題',
    '困難', '苦しい', '痛い', '不満', '怒り', '憎しみ', '敗北', 'ダメ',
    'bad', 'terrible', 'awful', 'hate', 'sad', 'angry', 'failure',
    'problem', 'difficult', 'pain', 'worst', 'horrible'
}

# MARK: - テキスト前処理クラス
class TextPreprocessor:
    """テキストの前処理を行うクラス"""
    
    @staticmethod
    def normalize(text: str) -> str:
        """テキストを正規化（小文字化、余分な空白削除）"""
        # 複数の空白を1つに統一
        text = re.sub(r'\s+', ' ', text)
        # 先頭・末尾の空白を削除
        text = text.strip()
        return text
    
    @staticmethod
    def tokenize_words(text: str) -> List[str]:
        """単語に分割（簡易版トークナイザー）"""
        # 英数字とひらがな・カタカナ・漢字を抽出
        words = re.findall(r'[a-zA-Z]+|[ぁ-んァ-ヶー一-龯]+', text)
        # 小文字化して返す
        return [word.lower() for word in words if len(word) > 1]
    
    @staticmethod
    def tokenize_sentences(text: str) -> List[str]:
        """文に分割"""
        # 句点、ピリオド、改行で分割
        sentences = re.split(r'[。．\n]|\.(?=\s|$)', text)
        # 空文字列を除外して返す
        return [s.strip() for s in sentences if s.strip()]
    
    @staticmethod
    def remove_stopwords(words: List[str]) -> List[str]:
        """ストップワードを除去（簡易版）"""
        # 日本語と英語の一般的なストップワード
        stopwords = {
            'の', 'に', 'は', 'を', 'た', 'が', 'で', 'て', 'と', 'し', 'れ',
            'さ', 'ある', 'いる', 'も', 'する', 'から', 'な', 'こと', 'として',
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were'
        }
        return [word for word in words if word not in stopwords]

# MARK: - N-gramジェネレータ
class NGramGenerator:
    """N-gramを生成するクラス（ジェネレータを使用）"""
    
    @staticmethod
    def generate(words: List[str], n: int) -> Generator[Tuple[str, ...], None, None]:
        """N-gramをジェネレータで生成（メモリ効率的）"""
        if len(words) < n:
            return
        
        # スライディングウィンドウでN-gramを生成
        for i in range(len(words) - n + 1):
            yield tuple(words[i:i + n])
    
    @staticmethod
    def get_top_ngrams(words: List[str], n: int, top_k: int = 10) -> List[Tuple[Tuple[str, ...], int]]:
        """頻出N-gramを取得"""
        ngrams = list(NGramGenerator.generate(words, n))
        counter = Counter(ngrams)
        return counter.most_common(top_k)

# MARK: - 感情分析クラス
class SentimentAnalyzer:
    """感情分析を行うクラス"""
    
    @staticmethod
    def analyze_sentiment(words: List[str]) -> float:
        """
        感情スコアを計算
        戻り値: -1.0（ネガティブ）〜 1.0（ポジティブ）
        """
        positive_count = sum(1 for word in words if word in POSITIVE_WORDS)
        negative_count = sum(1 for word in words if word in NEGATIVE_WORDS)
        
        total = positive_count + negative_count
        if total == 0:
            return 0.0  # 中立
        
        # ポジティブ・ネガティブの比率から-1.0〜1.0のスコアを計算
        score = (positive_count - negative_count) / total
        return round(score, 3)
    
    @staticmethod
    def classify_sentiment(score: float) -> str:
        """感情スコアを分類"""
        if score > 0.3:
            return "ポジティブ 😊"
        elif score < -0.3:
            return "ネガティブ 😞"
        else:
            return "中立 😐"

# MARK: - 可読性分析クラス
class ReadabilityAnalyzer:
    """テキストの可読性を評価するクラス"""
    
    @staticmethod
    def calculate_readability(char_count: int, word_count: int, sentence_count: int) -> float:
        """
        可読性スコアを計算（簡易版）
        数値が小さいほど読みやすい
        """
        if sentence_count == 0 or word_count == 0:
            return 0.0
        
        # 平均文長と平均語長から可読性を計算
        avg_words_per_sentence = word_count / sentence_count
        avg_chars_per_word = char_count / word_count
        
        # スコア計算（独自の簡易式）
        score = (avg_words_per_sentence * 0.5) + (avg_chars_per_word * 2)
        return round(score, 2)
    
    @staticmethod
    def evaluate_readability(score: float) -> str:
        """可読性スコアを評価"""
        if score < 10:
            return "非常に読みやすい ✨"
        elif score < 15:
            return "読みやすい 👍"
        elif score < 20:
            return "普通 ✓"
        elif score < 25:
            return "やや難しい ⚠️"
        else:
            return "難しい 📚"

# MARK: - メインの分析クラス
class TextAnalyzer:
    """テキストの総合分析を行うメインクラス"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.readability_analyzer = ReadabilityAnalyzer()
    
    @measure_time
    def analyze_file(self, filepath: str) -> AnalysisResult:
        """ファイルを読み込んで分析"""
        # コンテキストマネージャでファイルを読み込み
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read()
        except FileNotFoundError:
            raise FileReadError(f"ファイルが見つかりません: {filepath}")
        except Exception as e:
            raise FileReadError(f"ファイル読み込みエラー: {e}")
        
        return self.analyze_text(text)
    
    def analyze_text(self, text: str) -> AnalysisResult:
        """テキストを分析"""
        # 空テキストチェック
        if not text.strip():
            raise InvalidTextError("空のテキストは分析できません")
        
        # テキストを正規化
        normalized_text = self.preprocessor.normalize(text)
        
        # トークナイズ
        words = self.preprocessor.tokenize_words(normalized_text)
        sentences = self.preprocessor.tokenize_sentences(text)
        
        # ストップワード除去
        filtered_words = self.preprocessor.remove_stopwords(words)
        
        # 基本統計
        char_count = len(text)
        word_count = len(words)
        sentence_count = len(sentences)
        unique_words = len(set(filtered_words))
        
        # 語彙の多様性（ユニーク単語数 / 総単語数）
        lexical_diversity = unique_words / word_count if word_count > 0 else 0.0
        
        # 平均値を計算
        avg_word_length = sum(len(word) for word in words) / word_count if word_count > 0 else 0.0
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0.0
        
        # 頻出単語を抽出（上位10件）
        word_counter = Counter(filtered_words)
        top_words = word_counter.most_common(10)
        
        # 感情分析
        sentiment_score = self.sentiment_analyzer.analyze_sentiment(words)
        
        # 可読性分析
        readability_score = self.readability_analyzer.calculate_readability(
            char_count, word_count, sentence_count
        )
        
        # 分析結果を返す
        return AnalysisResult(
            char_count=char_count,
            word_count=word_count,
            sentence_count=sentence_count,
            avg_word_length=round(avg_word_length, 2),
            avg_sentence_length=round(avg_sentence_length, 2),
            unique_words=unique_words,
            lexical_diversity=round(lexical_diversity, 3),
            sentiment_score=sentiment_score,
            top_words=top_words,
            readability_score=readability_score
        )
    
    def analyze_multiple_files(self, filepaths: List[str]) -> Dict[str, AnalysisResult]:
        """複数ファイルを一括分析"""
        results = {}
        
        for filepath in filepaths:
            try:
                print(f"\n📄 分析中: {filepath}")
                result = self.analyze_file(filepath)
                results[filepath] = result
            except TextAnalyzerError as e:
                print(f"⚠️  {filepath} のエラー: {e}")
                continue
        
        return results
    
    def export_results(self, results: Dict[str, AnalysisResult], output_file: str):
        """分析結果をJSON形式で出力"""
        # AnalysisResultを辞書に変換
        export_data = {
            filepath: result.to_dict()
            for filepath, result in results.items()
        }
        
        # JSONファイルに書き込み
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        
        print(f"💾 結果をエクスポート: {output_file}")

# MARK: - レポート生成クラス
class ReportGenerator:
    """分析結果のレポートを生成"""
    
    @staticmethod
    def print_result(result: AnalysisResult, filename: str = ""):
        """分析結果をコンソールに表示"""
        print("\n" + "=" * 70)
        if filename:
            print(f"📊 分析レポート: {filename}")
        else:
            print("📊 分析レポート")
        print("=" * 70)
        
        # 基本統計
        print("\n【基本統計】")
        print(f"  文字数:           {result.char_count:,}")
        print(f"  単語数:           {result.word_count:,}")
        print(f"  文数:             {result.sentence_count:,}")
        print(f"  ユニーク単語数:   {result.unique_words:,}")
        print(f"  語彙多様性:       {result.lexical_diversity:.3f}")
        
        # 平均値
        print("\n【平均値】")
        print(f"  平均単語長:       {result.avg_word_length:.2f}文字")
        print(f"  平均文長:         {result.avg_sentence_length:.2f}単語")
        
        # 感情分析
        print("\n【感情分析】")
        sentiment_class = SentimentAnalyzer.classify_sentiment(result.sentiment_score)
        print(f"  感情スコア:       {result.sentiment_score:+.3f}")
        print(f"  判定:             {sentiment_class}")
        
        # 可読性
        print("\n【可読性】")
        readability_eval = ReadabilityAnalyzer.evaluate_readability(result.readability_score)
        print(f"  可読性スコア:     {result.readability_score:.2f}")
        print(f"  評価:             {readability_eval}")
        
        # 頻出単語
        print("\n【頻出単語（上位10件）】")
        for i, (word, count) in enumerate(result.top_words, 1):
            print(f"  {i:2d}. {word.ljust(15)} {count:4d}回")
        
        print("=" * 70 + "\n")

# MARK: - サンプルテキスト生成
class SampleTextGenerator:
    """テスト用のサンプルテキストを生成"""
    
    @staticmethod
    def generate(filepath: str):
        """サンプルテキストファイルを作成"""
        sample_text = """
人工知能の発展と未来

近年、人工知能（AI）技術は驚異的な進化を遂げています。機械学習やディープラーニングの発展により、
画像認識、自然言語処理、音声認識など、様々な分野で素晴らしい成果が生まれています。

特に大規模言語モデルの登場は、自然な対話を実現し、多くの人々に感動を与えました。
これらの技術は、医療、教育、ビジネスなど、あらゆる分野で活用されています。

しかし、AI技術の発展には課題も存在します。倫理的な問題、プライバシーの保護、
雇用への影響など、慎重に考慮すべき点が多くあります。

今後、人間とAIが協力して、より良い未来を創造していくことが期待されています。
技術の進歩を歓迎しつつ、責任ある開発と利用が求められます。

Artificial intelligence is transforming our world in amazing ways. 
The development of AI technology brings both opportunities and challenges.
We must work together to ensure that AI benefits all of humanity.
        """
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(sample_text.strip())
        
        print(f"📝 サンプルテキストを生成: {filepath}")

# MARK: - メイン実行部分
def main():
    print("🚀 テキスト分析システム起動\n")
    
    try:
        # サンプルテキストを生成
        sample_file = "sample_text.txt"
        SampleTextGenerator.generate(sample_file)
        
        # 分析器を初期化
        analyzer = TextAnalyzer()
        
        # ファイルを分析
        result = analyzer.analyze_file(sample_file)
        
        # 結果を表示
        ReportGenerator.print_result(result, sample_file)
        
        # N-gram分析（追加機能）
        print("📈 バイグラム分析（頻出2単語の組み合わせ）")
        with open(sample_file, 'r', encoding='utf-8') as f:
            text = f.read()
        words = TextPreprocessor.tokenize_words(text)
        filtered_words = TextPreprocessor.remove_stopwords(words)
        
        top_bigrams = NGramGenerator.get_top_ngrams(filtered_words, n=2, top_k=5)
        for i, (bigram, count) in enumerate(top_bigrams, 1):
            print(f"  {i}. {' '.join(bigram)}: {count}回")
        
        # 結果をJSON出力
        print("\n💾 結果をエクスポート中...")
        analyzer.export_results({sample_file: result}, "analysis_result.json")
        
        print("\n🎉 処理が正常に完了しました！")
        
    except TextAnalyzerError as e:
        print(f"❌ エラー: {e}")
    except Exception as e:
        print(f"❌ 予期しないエラー: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
