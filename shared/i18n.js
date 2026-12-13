/**
 * Pure Local Brain Live Studio — Unified JA / EN Bilingual Engine
 * - Auto-detects ?lang=en|ja -> localStorage -> navigator.language (English browsers default to EN!)
 * - Instant, lossless JA <-> EN switching via WeakMap original-text storage (no page reload needed)
 * - Translates static DOM text, placeholders, titles, dynamic JS updates (MutationObserver),
 *   and Canvas 2D fillText labels seamlessly.
 */
(function () {
  const STORAGE_KEY = "local_brain_studio_lang";

  const EXACT = {
    // --- Shell (index.html) ---
    "Pure Local Brain — 統合ライブデモスタジオ（100% ブラウザ完結版）": "Pure Local Brain — Live Demo Studio (100% In-Browser)",
    "✏️ MNIST＋無制限オンライン学習（vs CNN）": "✏️ MNIST + Unlimited Online Learning (vs CNN)",
    "🎙️ 画像 ⇄ 音声 双方向": "🎙️ Vision ⇄ Audio Bidirectional",
    "🧠 1文字言語モデル（English）": "🧠 Char-Level Language Model (English)",
    "⚡ 論理ゲート オンライン学習": "⚡ Logic Gates Online Learning",
    "🔍 異常検知": "🔍 Anomaly Detection",
    "🎮 2択マインドリーダー": "🎮 2-Choice Mind-Reader",

    // --- Tab 1: Symbols / MNIST ---
    "描いて覚える脳AI デモ（MNIST ＋ 無制限オンライン追加・ラベル破棄）": "Draw-to-Learn Local Brain Demo (MNIST + Unlimited Online Classes)",
    "新しい記号を教える": "Teach a New Symbol",
    "左の黒枠に好きな記号を描いてラベル名を付け、": "Draw any symbol in the left box, enter a label name, and click ",
    "⚡ 描いた絵をこのラベルで学習！": "⚡ Teach Drawing with This Label!",
    "ボタンを押す。連続して同じ記号を教えても、他の記号を教えてもOK。": ". You can teach the same symbol repeatedly or add other symbols.",
    "手描きでテスト": "Test with Your Drawing",
    "右の黒枠に数字や先ほど学習させた記号を描いて、": "Draw a digit or your newly taught symbol in the right box and click ",
    "🔍 手描きテスト画像を両モデルで判定": "🔍 Classify Drawing with Both Models",
    "ボタンを押す。局所脳と CNN それぞれの分類結果が表示される。": ". Predictions from both the Local Brain and CNN will appear.",
    "さらに追加・ラベルを消去": "Add More & Forget Labels",
    "記号を追加し続けたりラベルを消去しても、": "Even as you keep adding new symbols or deleting labels, ",
    "局所脳は高い正答率を保っている": "the Local Brain maintains high accuracy",
    "一方、": ", whereas ",
    "CNN はどんどん分類精度が悪くなっていく": "the CNN rapidly degrades due to catastrophic forgetting",
    "。": ".",
    "🧠 Pure Local Brain（784→512→512・BP/Conv2d/Softmax ゼロ）": "🧠 Pure Local Brain (784→512→512 · Zero BP / Conv2d / Softmax)",
    "MNIST記憶維持: --%": "MNIST Retention: --%",
    "🔵 比較対象：PlainCNN（BP ＋ BatchNorm ＋ Softmax）": "🔵 Baseline: PlainCNN (BP + BatchNorm + Softmax)",
    "新しいラベルを追加学習（上限なし）＆ 既存ラベル管理": "Online Class Addition (Unlimited) & Class Management",
    "覚えさせるラベル名（自由に何個でも追加可）": "Label name to learn (add as many as you want)",
    "例: ☆, ハート, △, あ, 自分の名前...": "e.g., ☆, heart, △, A, your name...",
    "キャンバス消去": "Clear Canvas",
    "0〜9を全部破棄": "Forget All 0–9",
    "初期リセット": "Reset",
    "※ 既存ラベル名（または下のチップ）を選ぶと追加学習、新しい名前を入れると": "* Choosing an existing label reinforces it; entering a new name ",
    "無制限に新クラスが誕生": "creates unlimited new classes",
    "します。": ".",
    "同時テスト（未見 MNIST 実データ ＆ 手描き入力）": "Side-by-Side Test (Unseen MNIST & Hand-Drawn Input)",
    "未見 MNIST テスト数字（1,000枚からランダム出題）をクリック：": "Click an unseen MNIST test digit (sampled from 1,000 unseen images):",
    "テストキャンバス消去": "Clear Test Canvas",
    "Pure Local Brain 予測": "Pure Local Brain Prediction",
    "PlainCNN (BP+Softmax) 予測": "PlainCNN (BP+Softmax) Prediction",
    "28×28 入力": "28×28 Input",
    "L1 512 局所層": "L1 512 Local",
    "L2 512 局所層": "L2 512 Local",
    "クラスがありません。上のキャンバスに描いて新しいラベルを追加してください！": "No classes yet. Draw on the canvas above to add a new label!",
    "このラベルを破棄": "Forget this label",
    "破棄済み": "Forgotten",
    "既存MNISTなし（カスタムのみ）": "No base MNIST (custom only)",
    "ラベル名を入力してください！": "Please enter a label name!",

    // --- Tab 2: Multimodal Vision <-> Audio ---
    "局所脳 視覚⇄聴覚 スタジオ": "Local Brain Vision ⇄ Audio Studio",
    "絵と声を1組登録する": "Register 1 Drawing + Voice Pair",
    "左パネルの黒い枠に絵（例：丸）を描き、青ボタン": "Draw a shape (e.g. a circle) in the left box, click the blue ",
    "🎤 声を録音（1.3秒）": "🎤 Record Voice (1.3s)",
    "で名前（例：「まる」）を録音したら、赤ボタン": " button to say its name, then click the red ",
    "✨ 見聞きさせる": "✨ Experience Pair",
    "を押す。": " button.",
    "別のペアも1〜2組追加する": "Add 1–2 More Pairs",
    "別の絵と声（例：三角＋「さんかく」）でもう1〜2組登録する。教師ラベルなしで連合野にそれぞれの概念が自律形成される。": "Register 1–2 more drawing+voice pairs (e.g. triangle). Separate concepts self-organize in the association cortex without labels.",
    "片方だけで双方向テスト": "Bidirectional Test from Either Modality",
    "右パネルで": "In the right panel, test both ",
    "「絵だけ描いてテスト → 声を思い出す」": "\"Draw only → Recall voice\"",
    "、": " and ",
    "「声だけ録音してテスト → 絵を思い出す」": "\"Speak only → Recall drawing\"",
    "の双方向連想を試せる。": " bidirectional recall.",
    "👁️ 視覚局所脳": "👁️ Visual Local Brain",
    "⇄ 連合野（概念ニューロン） ⇄": "⇄ Association Cortex (Concept Neurons) ⇄",
    "聴覚局所脳 👂": "Auditory Local Brain 👂",
    "絵と声を見聞きさせる（ラベルなし）": "Experience Drawing + Voice (Zero Labels)",
    "↺ 記憶をリセット": "↺ Reset Memory",
    "絵を描き直す": "Clear Drawing",
    "🧠 連合野（32ニューロン）の発火パターンは自発的学習に任せます。思い出すときは連合野の発火ベクトル距離が最も近い体験を想起します": "🧠 Firing patterns in the 32-neuron association cortex self-organize spontaneously. Recall retrieves the memory with the closest association-cortex activity.",
    "音声：未録音（マイクで録音してください）": "Audio: Not recorded (use mic to record)",
    "✨ 見聞きさせる（自律学習）": "✨ Experience Pair (Unsupervised)",
    "双方向に思い出させる": "Bidirectional Recall",
    "👂 声 → 絵を思い出す": "👂 Voice → Recall Drawing",
    "🎤 声を聞かせる（1.3秒）": "🎤 Speak to Test (1.3s)",
    "教えた声や音を聞かせると、結びついた絵を思い出します": "Play or speak a learned sound to recall its associated drawing",
    "👁️ 絵 → 声を思い出す": "👁️ Drawing → Recall Voice",
    "⚡ 絵を見せる": "⚡ Show Drawing",
    "消去": "Clear",
    "まだ結果がありません": "No result yet",
    "まず左で「絵＋声」を 1〜3 組教えてみてください！": "Start by teaching 1–3 drawing + voice pairs on the left!",
    "🔊 思い出した声を再生": "🔊 Replay Recalled Voice",
    "🔊 再生": "🔊 Play",
    "マイクが使えない環境です（お試し音ボタンを使えます）": "Microphone unavailable (you can use the built-in test sounds)",
    "🔴 録音中... 話してください！": "🔴 Recording... Speak now!",
    "マイク許可が必要です（お試し音でも遊べます）": "Microphone permission required (or use test sounds)",
    "音声：✅ マイク録音済み！": "Audio: ✅ Mic recorded!",
    "記憶した絵": "Stored drawing",
    "記憶した声": "Stored voice",
    "先に🎤マイクで声を録音してください！": "Please record audio with the 🎤 mic first!",
    "まず左で「絵＋声」を1つ以上見聞きさせてください！": "Please teach at least one drawing + voice pair on the left first!",
    "リセットしました": "Memory reset",

    // --- Tab 3: Char LM ---
    "Pure Local Brain Neocortex — 1文字ずつ考える脳デモ（最新マルチコラム版）": "Pure Local Brain Neocortex — Character-by-Character Language Model Demo",
    "Pure Local Brain Neocortex — 最新マルチコラム＋ヘブ連想 言語モデルデモ": "Pure Local Brain Neocortex — Multi-Column + Hebbian Language Model Demo",
    "100% アドホックなし・完全局所学習のみ（ZERO Tokenizer / ZERO BP / ZERO BPTT / ZERO Attention / ZERO KV-Cache）": "100% Pure Local Learning (ZERO Tokenizer / ZERO BP / ZERO BPTT / ZERO Attention / ZERO KV-Cache)",
    "書き出しの英文を選ぶ": "Choose an English Prompt",
    "左上の": "Click a ",
    "プリセットボタン": "Preset button",
    "を1つ押すか、テキスト欄に好きな英語の冒頭を入力する（単語分割なしで1文字ずつ処理）。": " at top-left or type any English opening (processed 1 raw character at a time, no tokenizer).",
    "1文字ずつ生成してみる": "Generate Character by Character",
    "青ボタン": "Click ",
    "▶ 1文字ずつ連続生成": "▶ Stream Generate (1 char/step)",
    "（または緑ボタン": " (or ",
    "＋1文字だけ進める": "+1 Char Step",
    "）を押すと、KV-Cacheゼロ・定数メモリのまま続きを生成する。": ") to generate text with zero KV-Cache and O(1) constant memory.",
    "候補クリック＆脳内発火を観察": "Click Candidates & Watch Cortical Firing",
    "下段の": "Click any item in ",
    "次の1文字候補（Top-8）": "Next-Character Candidates (Top-8)",
    "をクリックして好きな文字を割り込ませたり、右図でリアルタイムのコラム発火を観察できる。": " below to steer generation, and watch live cortical column firing on the right.",
    "プロンプト入力 & 1文字ずつリアルタイム生成": "Prompt Input & Real-Time 1-Char Generation",
    "準備完了": "Ready",
    "↺ 記憶リセット＆読込": "↺ Reset State & Load",
    "生成速度 (ms/字)": "Speed (ms/char)",
    "クリックするとその1文字を強制入力できます": "Click a candidate to inject that character",
    "読み込み済み文字数": "Characters Processed",
    "0 文字": "0 chars",
    "定数メモリ状態（KV-Cacheなし）": "Constant Memory State (No KV-Cache)",
    "検証スコア": "Validation Score",
    "大脳皮質ニューロン発火 & 信号フロー（Φ = ∏ Φc）": "Cortical Firing & Signal Flow (Φ = ∏ Φc)",
    "32コラム発火＋16短期〜長期記憶＋ヘブ連想＋全層直接出力": "32 Columns + 16 Multi-Timescale Memories + Hebbian Assoc + Direct Readout",
    "皮質ニューロン群（640個 → 32コラム発火）": "Cortical Neurons (640 → 32 Columns)",
    "16ヘッド記憶 (短→長)": "16-Head Memory (Short→Long)",
    "入力 1文字 →": "Input Char →",
    "次の1文字予測 →": "Next-Char Pred →",
    "プロンプトを1文字ずつ読込中...": "Reading prompt 1 char at a time...",
    "⏸ 一時停止": "⏸ Pause",

    // --- Tab 4: Logic Gates ---
    "Pure Local Brain — 2値論理ゲート オンライン局所学習デモ": "Pure Local Brain — Bidirectional Logic Gates Online Learning Demo",
    "⚡ 2値論理ゲート 完全双方向オンライン局所学習デモ（Pure Local Brain）": "⚡ Bidirectional Logic Gates Online Local Learning Demo (Pure Local Brain)",
    "BPゼロ・Softmaxゼロ・重み共有ゼロ｜入力↔隠れ（W1 / W_td）・隠れ↔隠れ（横結合 W_lat）・隠れ↔出力（W2 / B2）すべて双方向＆局所ヘブ則！": "Zero BP · Zero Softmax · Zero Weight Transport | Fully bidirectional W1/W_td, lateral W_lat, and W2/B2 with strictly local Hebbian plasticity!",
    "完全双方向 2 ↔ 8B(W_lat) ↔ 1": "Bidirectional 2 ↔ 8B(W_lat) ↔ 1",
    "全4パターンに好きにラベルを付ける": "Label All 4 Binary Patterns",
    "0 か 1 の入力が 2 つある全 4 パターン（0,0 / 0,1 / 1,0 / 1,1）に対して、左の表の": "For all 4 binary input pairs (0,0 / 0,1 / 1,0 / 1,1), click the ",
    "目標出力（0 / 1）": "Target (0 / 1)",
    "ボタンで好きにラベル付けをする。": " buttons on the left to assign any truth table (e.g. XOR, XNOR, AND).",
    "連続学習を押して覚えさせる": "Start Continuous Local Learning",
    "▶ 連続学習": "▶ Continuous Learn",
    "ボタンを押すと、設定した入力とラベルの組み合わせをリアルタイムに学習し始める。": " at top-left to begin real-time online local learning.",
    "正しく予測できるようになる": "Watch It Converge in Real Time",
    "学習が進むにつれて、すべての入力とラベルの組み合わせを正しく予測できるようになっていく（左の予測バーや右の 2D マップで確認できる）。": "As learning progresses, all 4 input-target pairs converge accurately (shown in the prediction bars and the 2D output map).",
    "🔄 重みリセット": "🔄 Reset Weights",
    "速度": "Speed",
    "学習率": "Learn Rate",
    "逆向き結合 (B2 / W": "Feedback (B2 / W",
    "隠れ層内 横結合 (W": "Lateral (W",
    "入力と目標出力の設定": "Inputs & Target Labels",
    "出力ボタンで 0 / 1 切替": "Click target to toggle 0 / 1",
    "入力 (2値)": "Input (2-bit)",
    "目標出力": "Target",
    "モデルの予測出力": "Model Prediction",
    "個別学習": "1-Step",
    "入力サンプル数": "Samples Fed",
    "正解数 (4パターン)": "Correct (of 4)",
    "平均予測誤差": "Mean Error",
    "待機中：「▶ 連続学習」または各行の「1回学習」を押してください。": "Idle: Click \"▶ Continuous Learn\" or \"1 Step\" on any row.",
    "局所脳ネットワーク（リアルタイム発火＆シナプス変化）": "Local Brain Circuit (Live Firing & Synaptic Plasticity)",
    "完全双方向": "Bidirectional",
    "順方向 興奮 (W > 0)": "Forward Excitatory (W > 0)",
    "順方向 抑制 (W < 0)": "Forward Inhibitory (W < 0)",
    "隠れ層内 双方向横結合 W": "Intra-Layer Lateral W",
    "逆向き B": "Feedback B",
    "平衡ズレ (π − p̂)": "Equilibrium Shift (π − p̂)",
    "平衡緩和 (双方向):": "Relaxation (Bidirectional):",
    "重み更新 (局所ヘブ):": "Weights (Local Hebbian):",
    "バイアス更新 (局所):": "Biases (Local):",
    "2D 出力マップ（入力1 × 入力2 → 出力）": "2D Output Map (Input 1 × Input 2 → Output)",
    "青=出力1 / 赤=出力0": "Blue = 1 / Red = 0",
    "オンライン学習曲線": "Online Learning Curve",
    "目標出力との平均誤差": "Mean Prediction Error",
    "出力: 0": "Target: 0",
    "出力: 1": "Target: 1",
    "1回学習": "1 Step",
    "この入力と目標出力を1回モデルに入力して学習": "Feed this input-target pair once",
    "✓ 一致": "✓ Match",
    "× 不一致": "× Miss",
    "入力1": "In 1",
    "入力2": "In 2",
    "出力": "Out",
    "入力 (2)": "Input (2)",
    "隠れ層 (8 Bernoulli)": "Hidden (8 Bernoulli)",
    "出力 (1)": "Output (1)",

    // --- Tab 5: Anomaly Detection ---
    "異常検知（実写 MVTec AD・リアルタイム局所学習）": "Anomaly Detection (Real MVTec AD · Real-Time Local Learning)",
    "🔍 異常検知（実写 MVTec AD・リアルタイム局所学習）": "🔍 Anomaly Detection (Real MVTec AD · Real-Time Local Learning)",
    "全220枚学習 / 未見115枚 評価：": "220 Normal Trained / 115 Unseen Tested:",
    "正常/異常の判定精度 (AUROC)": "Normal / Defect AUROC",
    "ランダムな正常品40枚を学習": "Train on 40 Random Normal Photos",
    "▶ リアルタイム学習スタート": "▶ Start Live Training",
    "を押すと、全220枚の正常画像から毎回ランダムに40枚を抽出し、未見のテスト画像もランダムに選んでゼロから局所学習を始める。": " samples 40 random normal photos out of 220 and picks a random unseen test photo to begin live local learning from scratch.",
    "自由エネルギーの変化を見る": "Watch Free Energy Drop on Normal Regions",
    "5〜10枚ほど学習すると正常な金属部分が青く落ち着き、": "After just 5–10 normal photos, normal metal settles to cool blue while ",
    "傷・変色・変形・裏返しの箇所だけが赤く残る": "only scratches, color defects, bends, or flips glow red",
    "様子と右上の AUROC 推移が見える。": ", alongside the live AUROC curve.",
    "何度でもランダムに試す": "Inspect Any Unseen Photo or Re-Roll",
    "下のギャラリー（未見20枚）をクリックして別の異常に切り替えたり、再度スタートを押して": "Click any unseen test photo below to switch defects, or restart to verify on ",
    "別のランダム正常画像セット": "a brand-new random normal training set",
    "でも異常検知できることを確認できる。": ".",
    "▶ リアルタイム学習スタート（ランダム40枚）": "▶ Start Live Training (Random 40)",
    "▶ リアルタイム学習を再開": "▶ Resume Live Training",
    "⏸ 学習を一時停止": "⏸ Pause Training",
    "＋1枚 正常品を学習": "+1 Normal Photo",
    "↺ 未学習（0枚）にリセット": "↺ Reset (0 Photos)",
    "⚡ 全220枚学習済みへ": "⚡ Jump to All 220",
    "学習済み正常品:": "Normal Seen:",
    "枚": "",
    "局所プロトタイプ:": "Local Prototypes:",
    "1枚更新:": "Per-Image Update:",
    "読み込み中...": "Loading...",
    "📈 リアルタイム判定精度推移（未見20枚）": "📈 Live AUROC Trajectory (20 Unseen Photos)",
    "■ 判定精度 (AUROC)": "■ Detection AUROC",
    "実写 MVTec AD 全220枚パック（4.2 MB）を読み込み中...": "Loading real MVTec AD 220-photo pack (4.2 MB)...",
    "📷 検査対象（未見の実写写真）": "📷 Inspection Target (Unseen Real Photo)",
    "元画像": "Input Photo",
    "人手アノテーション正解マスク": "Ground-Truth Defect Mask",
    "🧠 Pure Local Brain（ライブ局所学習・BPなし）": "🧠 Pure Local Brain (Live Local Learning · Zero BP)",
    "未学習": "Untrained",
    "異常検出 (NG)": "Defect (NG)",
    "正常判定 (OK)": "Normal (OK)",
    "異常 (NG)": "Defect (NG)",
    "正常 (OK)": "Normal (OK)",
    "自由エネルギー 重ね合わせ": "Free Energy Overlay",
    "局所自由エネルギーマップ": "Local Free Energy Map",
    "最大自由エネルギー:": "Peak Free Energy:",
    "正常/異常の判定精度:": "Live Detection AUROC:",
    "正常品しきい値": "Normal threshold",
    "🧪 未見の実写テスト画像 20 枚（クリックして検査対象を切替）": "🧪 20 Unseen Real Test Photos (Click to Inspect)",
    "正常 (good)": "Normal (good)",
    "変形 (bent)": "Bent",
    "変色 (color)": "Color",
    "裏返し (flip)": "Flip",
    "傷 (scratch)": "Scratch",
    "⚡ 全220枚学習済み": "⚡ All 220 Normal Trained",
    "未学習（0枚）— スタートでランダム40枚を学習": "Untrained (0) — Click Start for 40 random normal photos",

    // --- Tab 6: Mind-Reader ---
    "2択マインドリーダー（Pure Local Brain）": "2-Choice Mind-Reader (Pure Local Brain)",
    "🎮 2択マインドリーダー（人間の「ランダム」をリアルタイム予測）": "🎮 2-Choice Mind-Reader (Real-Time Human Pattern Prediction)",
    "ランダムに左か右を押す": "Press Left or Right Randomly",
    "下の": "Tap ",
    "◀ 左 (L)": "◀ Left (L)",
    "か": " or ",
    "右 (R) ▶": "Right (R) ▶",
    "（キーボードの `← / →` または `A / D`）を、なるべくランダムになるようにテンポよく連打する。": " (keys ← / → or A / D) as randomly as you can.",
    "先読みが当たっていくのを見る": "Watch the Local Brain Read Your Habits",
    "あなたが押す": "The AI locks its prediction ",
    "前": "before",
    "に AI の予測はロックされており、10〜20 手ほど打つと無意識のパターンが読まれ、AI の的中率が 50% を超えて上がっていく。": " you press. After 10–20 moves, your subconscious habits are learned and accuracy climbs above 50%.",
    "途中で癖を変えて対決": "Switch Habits Mid-Game",
    "途中でわざと打ち方を変えると自由エネルギー（驚き度）が跳ね上がり、数手で新しい癖に再適応する。本物の乱数（50%）との比較テストも試せる。": "Deliberately change your style mid-game to see Free Energy spike, then watch the brain re-adapt in a few moves. You can also test true randomness (~50%).",
    "試行回数": "Moves",
    "目安：まず 20〜30 手": "Try 20–30 moves first",
    "AI の的中率（通算）": "AI Accuracy (Overall)",
    "ランダム基準 = 50.0%": "Random baseline = 50.0%",
    "AI の的中率（直近20手）": "AI Accuracy (Last 20)",
    "まだデータ収集中": "Collecting moves...",
    "自由エネルギー（驚き度）": "Free Energy (Surprise)",
    "癖を破ると急上昇": "Spikes when you break habit",
    "🧠 AI は最初の一手を予測して待機中...": "🧠 AI has locked its prediction for Move #1...",
    "左（← / A）か右（→ / D）を押すと、ロック済みの予測が開示されます": "Press Left (← / A) or Right (→ / D) to reveal the locked prediction",
    "🔒 次の一手を予測ロック済み": "🔒 Next move prediction locked",
    "キーボード：← または A": "Keys: ← or A",
    "キーボード：→ または D": "Keys: → or D",
    "↺ 記憶をリセットして最初から": "↺ Reset Memory",
    "🎲 本物の乱数で 20 回テスト（約50%になるか確認）": "🎲 Test 20 True-Random Moves (~50% check)",
    "🤖 癖のある疑似プレイヤーで 20 回テスト": "🤖 Test 20 Habit-Bot Moves",
    "※ 後出しなし：押す前に計算した確率 p で判定しています": "* Zero cheating: judged strictly by probability p locked before your input",
    "📈 AI 予測的中率のリアルタイム推移": "📈 Real-Time AI Accuracy Trajectory",
    "■ 直近20手": "■ Last 20",
    "--- 通算": "--- Overall",
    "🧠 多様な時定数の巡回膜電位（速い ← → 遅い・64ニューロン）": "🧠 Multi-Timescale Recurrent Membrane Potentials (Fast ← → Slow · 64 Neurons)",
    "確信度: --": "Confidence: --",
    "■ 赤": "■ Red",
    "= AI が先読み的中": "= AI predicted right",
    "■ 緑": "■ Green",
    "= あなたが AI を出し抜いた": "= You outsmarted AI",
    "癖を観察中...": "Observing your habits...",
    "🔥 完全に癖を読まれています！": "🔥 Your habits are completely read!",
    "👀 AI が優勢（癖を検出中）": "👀 AI is ahead (detecting habits)",
    "🛡️ 見事！AI を翻弄中": "🛡️ Impressive! Outsmarting the AI",
    "⚖️ 互角（ランダムに近い）": "⚖️ Even (close to random)",
  };

  // Regex rules for dynamic strings & long prose paragraphs
  const PATTERNS = [
    // Symbols
    [/^MNIST記憶維持:\s*(.+)$/, "MNIST Retention: $1"],
    [/^現在の記憶クラス（(\d+)個）— ✕ で個別破棄 \/ クリックで選択$/, "Stored Classes ($1) — ✕ to forget / click to select"],
    [/^出力 (\d+)クラス(.*)$/, "Output $1 classes$2"],
    [/^全 (\d+) クラスから同時判定$/, "Classified across all $1 classes"],
    // Multimodal
    [/^音声：✅ (.+) を選択中$/, "Audio: ✅ Selected $1"],
    [/^自発発火 (\d+)個$/, "$1 active neurons"],
    [/^🧠 連合野の (\d+) 個のニューロンが自発的に発火し「(.+)」を学習！$/, "🧠 $1 association neurons fired spontaneously and learned \"$2\"!"],
    [/^👂 声 → 連合野\((\d+)個発火\) →/, "👂 Voice → Assoc ($1 active) →"],
    [/^👁️ 絵 → 連合野\((\d+)個発火\) →/, "👁️ Drawing → Assoc ($1 active) →"],
    // CharLM
    [/^(\d+) 文字$/, "$1 chars"],
    [/^([\d.]+) KB（定数 O\(1\)）$/, "$1 KB (Constant O(1))"],
    [/^読込完了（(.+) ms）$/, "Loaded ($1 ms)"],
    [/^生成: 「(.*)」\(([\d.]+)%\) · (.+) ms$/, "Generated: \"$1\" ($2%) · $3 ms"],
    [/^(.+)（(\d+)コラム統合 Φ）$/, "$1 ($2-col fused Φ)"],
    // Logic
    [/^予測 ([\d.]+)$/, "Pred $1"],
    [/^直近データ:/, "Last sample:"],
    [/^入力 \((\d), (\d)\) → 目標出力 (\d)$/, "Input ($1, $2) → Target $3"],
    [/^モデルの予測出力=([\d.]+) \/ 誤差=([+\-\d.]+)$/, "Model pred=$1 / Error=$2"],
    [/^隠れ層 最大平衡ズレ \|π−p̂\| =$/, "Hidden max shift |π−p̂| ="],
    // Anomaly
    [/^ランダム抽出 #(\d+)$/, "Random Draw #$1"],
    [/^セット #(\d+)$/, "Set #$1"],
    [/^学習中: (\d+) \/ (\d+) 枚完了$/, "Training: $1 / $2 normal photos"],
    [/^正常品 (train\/good\/\d+\.png)$/, "Normal photo $1"],
    [/^読み込みエラー: (.+)$/, "Load error: $1"],
    [/^🎲 ランダム抽出された正常品ストリーム（全220枚中40枚・$/, "🎲 Randomly sampled normal stream (40 of 220 · "],
    [/^実写データセット$/, "Real-world dataset "],
    [/^の$/, " — each start samples 40 random normal photos out of 220 to train from scratch in your browser (zero backprop / zero pretraining)."],
    [/^正常品（全220枚）$/, "220 normal photos"],
    [/^から、スタートを押すたびにランダムに 40 枚を抽出してブラウザ上でゼロからリアルタイム局所学習.*$/, ""],
    [/^学習時に$/, "Zero defect photos or masks are shown during training. Click any unseen photo below to inspect live."],
    [/^異常画像も正解マスクも一切見せていません$/, ""],
    [/^。下のギャラリーから好きな実写画像をクリックすると、学習中でも即座に検査対象を切り替えられます。$/, ""],
    [/^毎回ランダムに選ばれた正常品を 1 枚ずつ見るだけで局所シナプスに正常分布が刻まれ、正常部位の自由エネルギーが下がる一方、$/, "Seeing random normal photos one by one imprints normal structure into local synapses, lowering Free Energy on normal metal while "],
    [/^異常箇所だけが赤く浮かび上がります$/, "only defects glow red"],
    [/^すべて学習時に一度も見せていない MVTec AD$/, "All unseen MVTec AD"],
    [/^画像です$/, "images"],
    // Mindreader
    [/^人間は完全にランダムな 2 択（左 \/ 右）を押し続けるのがとても苦手です。1 手打つたびに、$/, "Humans struggle to stay truly random in 2-choice (L/R) sequences. After every move, this "],
    [/^誤差逆伝播なし・BPTT なし$/, "zero-BP, zero-BPTT"],
    [/^の本モデル（多様な時定数の巡回膜電位＋局所ヘブ則）があなたの無意識の癖をリアルタイム学習して次の一手を先読みします。$/, " Pure Local Brain (multi-timescale recurrent potentials + local Hebbian plasticity) learns your subconscious habits in real time."],
    [/^🎯 AI の先読み的中！（AI: (.+) \/ あなた: (.+)）$/, "🎯 AI predicted right! (AI: $1 / You: $2)"],
    [/^🛡️ あなたの勝ち！（AI: (.+) \/ あなた: (.+)）$/, "🛡️ You beat the AI! (AI: $1 / You: $2)"],
    [/^直前の事前予測確率: 右=(\d+)% \/ 左=(\d+)% ｜ 驚き度\(自由エネルギー\)=([\d.]+)$/, "Locked prior prob: Right=$1% / Left=$2% | Surprise (Free Energy)=$3"],
    [/^次手の確信度: (\d+)%$/, "Next-move confidence: $1%"],
    [/^🔒 第 (\d+) 手の予測ロック済み$/, "🔒 Move #$1 prediction locked"],
    [/^#(\d+): 入力=(左|右) \/ (AI的中|回避)$/, "#$1: Input=$2 / $3"],
  ];

  function translateString(s) {
    if (!s || typeof s !== "string") return s;
    const lead = s.match(/^\s*/)[0];
    const trail = s.match(/\s*$/)[0];
    const core = s.trim();
    if (!core) return s;

    if (Object.prototype.hasOwnProperty.call(EXACT, core)) {
      return lead + EXACT[core] + trail;
    }
    for (const [re, rep] of PATTERNS) {
      if (re.test(core)) {
        let out = core.replace(re, rep);
        out = out.replace(/◀ 左 \(L\)/g, "◀ Left (L)").replace(/右 \(R\) ▶/g, "Right (R) ▶")
                 .replace(/=左/g, "=L").replace(/=右/g, "=R")
                 .replace(/AI的中/g, "AI Hit").replace(/回避/g, "Evaded");
        return lead + out + trail;
      }
    }
    return s;
  }

  function detectInitialLang() {
    try {
      const u = new URLSearchParams(window.location.search).get("lang");
      if (u === "en" || u === "ja") return u;
    } catch (_) {}
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === "en" || saved === "ja") return saved;
    } catch (_) {}
    const nav = (navigator.language || "ja").toLowerCase();
    return nav.startsWith("ja") ? "ja" : "en";
  }

  let currentLang = detectInitialLang();
  const origText = new WeakMap();
  const origAttr = new WeakMap();
  let origDocTitle = document.title;
  let applying = false;

  function processTextNode(node) {
    if (!node || !node.parentElement) return;
    const tag = node.parentElement.tagName;
    if (tag === "SCRIPT" || tag === "STYLE") return;
    if (!origText.has(node)) {
      origText.set(node, node.nodeValue);
    } else if (currentLang === "en") {
      // If JS dynamically overwrote the node with fresh Japanese text, refresh stored original
      const cur = node.nodeValue || "";
      if (/[\u3040-\u30ff\u4e00-\u9fff]/.test(cur)) {
        origText.set(node, cur);
      }
    }
    const base = origText.get(node);
    const target = currentLang === "en" ? translateString(base) : base;
    if (node.nodeValue !== target) {
      node.nodeValue = target;
    }
  }

  function processElementAttrs(el) {
    if (!el || el.nodeType !== 1) return;
    for (const attr of ["placeholder", "title"]) {
      if (!el.hasAttribute(attr)) continue;
      let map = origAttr.get(el);
      if (!map) { map = {}; origAttr.set(el, map); }
      const cur = el.getAttribute(attr);
      if (!(attr in map) || (currentLang === "en" && /[\u3040-\u30ff\u4e00-\u9fff]/.test(cur))) {
        map[attr] = cur;
      }
      const base = map[attr];
      const target = currentLang === "en" ? translateString(base) : base;
      if (cur !== target) el.setAttribute(attr, target);
    }
  }

  function applyToSubtree(root) {
    if (!root) return;
    applying = true;
    try {
      document.documentElement.lang = currentLang;
      if (!origDocTitle) origDocTitle = document.title;
      document.title = currentLang === "en" ? translateString(origDocTitle) : origDocTitle;

      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
      let n;
      while ((n = walker.nextNode())) {
        if (n.nodeType === 3) processTextNode(n);
        else if (n.nodeType === 1) processElementAttrs(n);
      }
    } finally {
      applying = false;
    }
  }

  // Hook CanvasRenderingContext2D.fillText so canvas labels translate automatically too!
  const origFillText = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function (text, x, y, maxWidth) {
    const t = (currentLang === "en" && typeof text === "string") ? translateString(text) : text;
    return maxWidth !== undefined
      ? origFillText.call(this, t, x, y, maxWidth)
      : origFillText.call(this, t, x, y);
  };

  function setLang(lang) {
    if (lang !== "ja" && lang !== "en") return;
    currentLang = lang;
    try { localStorage.setItem(STORAGE_KEY, lang); } catch (_) {}
    if (document.body) applyToSubtree(document.body);
    window.dispatchEvent(new CustomEvent("localbrain-lang-change", { detail: { lang } }));
  }

  // Listen for parent shell broadcasts
  window.addEventListener("message", (ev) => {
    if (ev.data && ev.data.type === "SET_LANG" && (ev.data.lang === "ja" || ev.data.lang === "en")) {
      setLang(ev.data.lang);
    }
  });

  // Observe dynamic DOM updates and translate SYNCHRONOUSLY in the microtask
  // (before the browser paints the frame -> zero 1-frame Japanese flash / layout jitter!)
  const obs = new MutationObserver((mutations) => {
    if (applying || currentLang !== "en") return;
    applying = true;
    try {
      for (const m of mutations) {
        if (m.type === "characterData") {
          processTextNode(m.target);
        } else if (m.type === "attributes") {
          processElementAttrs(m.target);
        } else if (m.type === "childList") {
          for (const node of m.addedNodes) {
            if (node.nodeType === 3) {
              processTextNode(node);
            } else if (node.nodeType === 1) {
              processElementAttrs(node);
              const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
              let n;
              while ((n = walker.nextNode())) {
                if (n.nodeType === 3) processTextNode(n);
                else if (n.nodeType === 1) processElementAttrs(n);
              }
            }
          }
        }
      }
    } finally {
      applying = false;
    }
  });

  function boot() {
    if (document.body) {
      applyToSubtree(document.body);
      obs.observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["title", "placeholder"] });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }

  window.LocalBrainI18n = {
    getLang: () => currentLang,
    setLang,
    t: translateString,
  };
})();
