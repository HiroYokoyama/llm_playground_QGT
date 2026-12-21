#!/usr/bin/env python3
from pathlib import Path

src_path = Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/output/quantum_gravity_icsf_htn.tex")
dst_path = Path("/working_dir/c_c41bebd31d29d698/artifacts/file_generation/ttl=63d/intermediate/icsf_htn_v2_draft.tex")

text = src_path.read_text(encoding="utf-8")

# 1. Update document metadata (pdftitle, header, title block) to clearly mark v2 Draft
text = text.replace(
    r"pdftitle={情報的因果スピンフォーム・ホログラフィックテンソルネットワーク（ICSF-HTN）：30体エージェント・コンソーシアムによる量子重力理論の統合構築と厳密監査},",
    r"pdftitle={情報的因果スピンフォーム・ホログラフィックテンソルネットワーク（ICSF-HTN）v2改訂草稿：Wave 3ストレステストおよびWave 4破綻点再構築の統合},",
    1,
)
text = text.replace(
    r"\fancyhead[L]{\small\color{gray}ICSF-HTN 量子重力理論の統合構築と厳密監査}",
    r"\fancyhead[L]{\small\color{gray}ICSF-HTN 量子重力理論（v2 改訂草稿）}",
    1,
)
text = text.replace(
    r"{\small 30-Agent Quantum Gravity Research Consortium（2026年12月21日）}",
    r"{\small 30-Agent Quantum Gravity Research Consortium（2026年12月21日・v2 改訂草稿：Wave 3/4 検証結果統合版）}",
    1,
)

# 2. Define the new Wave 3, Wave 4, and Wave 5 hook sections
new_sections = r"""%======================================================================
\section{Wave 3 ストレステスト：6大未解決問題への定量的攻撃}
%======================================================================

第1版（第1〜6部門）で提示した10項目監査のうち、特に \textbf{PARTIAL} および \textbf{OPEN} と判定された構造的弱点を標的として、数値計算および厳密解析による6つの独立ストレステスト（Wave 3）を実施した。以下、各テストの定量的検証結果と認識論的判定を整理する（一覧は表~\ref{tab:wave3}）。

\begin{table}[!htbp]
  \centering
  \caption{Wave 3 ストレステスト（6大未解決問題への定量的攻撃）の結果一覧}
  \label{tab:wave3}
  \footnotesize
  \begin{tabularx}{\linewidth}{@{}c p{2.8cm} L c L@{}}
    \toprule
    \textbf{\#} & \textbf{検証対象} & \textbf{主要検証指標・数値結果} & \textbf{判定} & \textbf{限界・次段課題} \\
    \midrule
    1 & 2D 湾曲ド・ジッター因果集合 BDG 作用 & 曲率検出に成功；期待値に $12\times$ の減衰を確認 & \textbf{\color{partcol}PARTIAL} & 2次元検証のみ；4D への拡張が必須 \\
    2 & 標準模型（SM）結合 4D FRG & SM 物質結合下でも Reuter 固定点の存続を確認 & \textbf{\color{partcol}PARTIAL} & 打ち切り（truncation）依存性が残存 \\
    3 & $R+R^2$ 4D FRG & UV 臨界面の関連方向数が 2〜3 本であることを確認 & \textbf{\color{partcol}PARTIAL} & 高次項（$R^3$・Goroff--Sagnotti）の安定性要確認 \\
    4 & 多ノード $SU(2)$ 四面体・2ノード HaPPY 符号 & ゲージ共変な閉包条件および 2ノード QEC 特性を検証 & \textbf{\color{partcol}PARTIAL} & 小規模ネットワークに限定；大規模 QES 検証が課題 \\
    5 & 4D 閉 FRW ド・ジッター ローレンツ経路積分（Dirichlet） & $N_3=+3+i$ のみ寄与（$h=-4\pi^2\approx -39.4784$）；全 $l\ge 2$ で $\operatorname{Re}(iS_{\mathrm{pert}}^{(2)})>0$（逆ガウス不安定性） & \textbf{\color{opencol}FAIL} & 境界条件・積分経路の再構築が必要（Wave 4~\#5） \\
    6 & LQC ダストバウンス＋LMYZ 外部計量 & $r_{\min}$ で普遍的な $40/3\approx 13.3333$ の Kretschmann 跳躍、$r<r_{\min}$ で $468M^4\alpha^2/r^{12}$ 特異点壁 & \textbf{\color{opencol}PARTIAL/FAIL} & 正則コア外部計量による再構築が必要（Wave 4~\#6） \\
    \bottomrule
  \end{tabularx}
\end{table}

\subsection{項目 \#1〜\#4：部分合格（PARTIAL）となった4項目の詳細}

\begin{enumerate}
  \item \textbf{\#1（2D 湾曲ド・ジッター因果集合 BDG 作用）}：平坦散布から湾曲した 2次元ド・ジッター因果集合へ拡張し、BDG 作用によるスカラー曲率の検出性能を検証した。その結果、離散因果区間数からの曲率シグナル自体は有意に検出されたものの、連続体極限値に対して $12\times$ の減衰が存在することが確認された。検証範囲が 2次元にとどまるため、判定は \textbf{\color{partcol}PARTIAL}（2D のみ）である。
  \item \textbf{\#2（SM 結合 4D FRG）}：純粋重力から標準模型（SM）物質場を組み合わせた 4次元汎関数くりこみ群（FRG）フローへ拡張した。SM 自由度の寄与の下でも Reuter 型非自明固定点が消失せず存続することを確認した。ただし固定点の位置および臨界指数の定量的挙動には打ち切り（truncation）依存性が残るため、判定は \textbf{\color{partcol}PARTIAL} である。
  \item \textbf{\#3（$R+R^2$ 4D FRG）}：Einstein--Hilbert 作用に $R^2$ 項を加えた 4次元 FRG 解析において、UV 固定点近傍の関連（relevant）方向数が 2〜3 本にとどまり、予言可能性が保たれることを確認した。高次演算子（特に 2ループ Goroff--Sagnotti 項と関係する $R^3$ セクター）まで含めた検証は未完了のため、判定は \textbf{\color{partcol}PARTIAL} である。
  \item \textbf{\#4（多ノード $SU(2)$ 四面体・2ノード HaPPY 符号）}：単一四面体を超えた多ノード構成において、$SU(2)$ ゲージ共変な閉包条件（closure constraint）および 2ノード HaPPY 型ホログラフィック符号の量子誤り訂正（QEC）性質を厳密に確認した。ネットワーク規模が小規模に限定されているため、判定は \textbf{\color{partcol}PARTIAL} である。
\end{enumerate}

\subsection{破綻点 \#5：4D 閉 FRW ド・ジッター Dirichlet ローレンツ経路積分（FAIL）}

4次元閉 Friedmann--Robertson--Walker（FRW）ミニスーパー空間において、無境界 Dirichlet 境界条件 $q(0)=0$、宇宙定数 $\Lambda=3$、終端スケール変数 $q_1=10$ を課した Feldbrugge--Lehners--Turok（FLT）厳密オンシェル作用は次式で与えられる：
\begin{equation}
  S_{\mathrm{FLT}}(N) = 2\pi^2 \left[ \frac{\Lambda^2}{36} N^3 + \left(3 - \frac{\Lambda}{2} q_1\right) N - \frac{3 q_1^2}{4 N} \right].
  \label{eq:sflt_w3}
\end{equation}
ここで $N$ はラプス変数である。元のローレンツ積分経路 $N \in (0, \infty)$ に対して Picard--Lefschetz 理論を適用すると、寄与する鞍点は $N_3 = +3 + i$ のみであり、その指数関数実部（モース関数）は
\begin{equation}
  h(N_3) = \operatorname{Re}\!\left[i S_{\mathrm{FLT}}(N_3)\right] = -4\pi^2 \approx -39.4784
\end{equation}
となる。しかしこの鞍点まわりのテンソル摂動（角運動量モード $l \ge 2$）の 2次作用を評価すると、すべての $l \ge 2$ に対して
\begin{equation}
  \operatorname{Re}\!\left(i S_{\mathrm{pert}}^{(2)}\right) > 0
\end{equation}
となり、摂動振幅が指数関数的に増大する\textbf{逆ガウス不安定性（inverse-Gaussian instability）}が発生する。したがって、Dirichlet 境界条件 $q(0)=0$ と $N\in(0,\infty)$ の組み合わせは明確に \textbf{\color{opencol}FAIL} と判定された。

\subsection{破綻点 \#6：LQC ダストバウンス＋LMYZ 外部計量（PARTIAL/FAIL）}

ループ量子宇宙論（LQC）の臨界密度 $\rho_c = 0.41\,\rho_{\mathrm{Pl}}$ によるダスト内部バウンスと、LMYZ 型外部真空計量
\begin{equation}
  F(r) = 1 - \frac{2M}{r} + \frac{\alpha M^2}{r^4}, \qquad \alpha = 1.1645
  \label{eq:lmyz_w3}
\end{equation}
を最小半径 $r_{\min}$ で接続したとき、2つの重大な曲率病理が現れる。第一に、接合面 $r_{\min}$ において内部と外部の Kretschmann スカラー $\mathcal{K} = R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}$ の間に普遍的な不連続跳躍
\begin{equation}
  \Delta \mathcal{K}\big|_{r=r_{\min}} = \frac{40}{3} \approx 13.3333
\end{equation}
が生じる（バウンス時衝撃波の定量的発現）。第二に、$r < r_{\min}$ の領域では遮蔽されない発散壁
\begin{equation}
  \mathcal{K}_{\mathrm{wall}}(r) \sim \frac{468 M^4 \alpha^2}{r^{12}}
\end{equation}
が残存し、正則な時空接続が破綻する。このため判定は \textbf{\color{opencol}PARTIAL/FAIL} とされた。

%======================================================================
\section{Wave 4 破綻点再構築：項目 \#5 および \#6 の抜本的改修}
%======================================================================

Wave 3 で顕在化した2つの破綻点（\#5：Dirichlet 経路積分の逆ガウス不安定性、\#6：LMYZ 外部計量の $r^{-12}$ 特異点壁と $40/3$ Kretschmann 跳躍）に対し、境界条件・積分経路および正則コア外部計量を再設計する再構築研究（Wave 4）を実施した。

\subsection{\#5 の再構築：Neumann 境界条件（\texorpdfstring{$p_0=-3i$}{p0=-3i}, Di Tucci--Lehners 処方）}

式~\eqref{eq:sflt_w3} の $1/N$ 極が Dirichlet 境界条件に起因する不安定性を招くため、初期運動量を固定する Neumann 境界条件 $p_0$（Di Tucci--Lehners 型）へ切り替える。このとき厳密な 3次オンシェル作用は
\begin{equation}
  \frac{S_{\mathrm{N}}(N)}{2\pi^2} = \frac{\Lambda^2}{9} N^3 - \frac{\Lambda p_0}{3} N^2 + \left(3 - \Lambda q_1 + \frac{p_0^2}{3}\right) N + p_0 q_1
  \label{eq:sn_w4}
\end{equation}
となり、$N=0$ における $1/N$ 極が完全に消滅する。停留点条件 $\partial S_{\mathrm{N}}/\partial N = 0$ から得られる鞍点は次の 2点である：
\begin{equation}
  N_s = \frac{p_0 \pm \sqrt{3\Lambda q_1 - 9}}{\Lambda}.
\end{equation}
$\Lambda=3, q_1=10$ の下で複素運動量 $p_0 = -3i$ を選択すると、2つの鞍点は $N_1 = -3 - i$ および $N_2 = +3 - i$ となり、両鞍点でのモース関数は
\begin{equation}
  h(N_1) = h(N_2) = +4\pi^2 \approx +39.4784
\end{equation}
を与える。さらに、全実軸経路 $(-\infty, +\infty) = \mathcal{J}_1 + \mathcal{J}_2$ が両鞍点の最急降下流の和として絶対収束する。この条件下でテンソル摂動（$l \ge 2$）の 2次作用実部を数値評価した結果を表~\ref{tab:wave4_neumann} に示す。すべての角運動量モードで $\operatorname{Re}(i S_{\mathrm{pert}}^{(2)}) < 0$ が成り立ち、$-a_1^2 k/2$ と整合する厳密なガウス抑制（安定化）が達成された。

\begin{table}[!htbp]
  \centering
  \caption{Wave 4~\#5：Neumann 境界条件（$p_0=-3i, \Lambda=3, q_1=10$）におけるテンソル摂動のガウス抑制検証}
  \label{tab:wave4_neumann}
  \small
  \begin{tabular}{@{}c c c@{}}
    \toprule
    \textbf{角運動量モード $l$} & \textbf{$\operatorname{Re}\!\left(i S_{\mathrm{pert}}^{(2)}\right)$} & \textbf{安定性評価（$-a_1^2 k / 2$ 整合）} \\
    \midrule
    $l = 2$  & $-6.6667$   & ガウス抑制（安定） \\
    $l = 5$  & $-23.3333$  & ガウス抑制（安定） \\
    $l = 10$ & $-50.7692$  & ガウス抑制（安定） \\
    $l = 20$ & $-102.6667$ & ガウス抑制（安定） \\
    $l = 50$ & $-254.0230$ & ガウス抑制（安定） \\
    \bottomrule
  \end{tabular}
\end{table}

\paragraph{トレードオフと判定（PASS WITH TRADE-OFF）}
本再構築には2つの不可欠なトレードオフが伴う。第一に、\textbf{複素運動量 $p_0 = -3i$ が厳密に必要}である（実の Neumann 条件は $q(0)\ge 1$ となり無境界条件 $q(0)=0$ に接続せず、実の Robin 条件でも臨界値 $|\beta_c|=2/3$ により $q(0)=0$ が実現しない）。第二に、原点におけるモース関数値が $h(0) = +60\pi^2 \approx +592.24$ と大きく正であるため、半直線 $(0, \infty)$ ではなく\textbf{全実軸経路 $(-\infty, +\infty)$} が必要となる。以上を踏まえ、Wave 4~\#5 の最終判定は \textbf{\color{passcol}PASS（トレードオフ付）} とする。

\subsection{\#6 の再構築：正則コア・バウンス外部計量（Hayward / AS / ハイブリッド）}

LMYZ 外部計量~\eqref{eq:lmyz_w3} の $r^{-12}$ 特異点壁と $40/3$ Kretschmann 跳躍を解消するため、3種類の正則コア外部計量を体系的に比較検証した。

\begin{enumerate}
  \item \textbf{純粋 Hayward 計量}：$F(r) = 1 - \frac{2Mr^2}{r^3 + 2\ell^2 M}$。原点曲率は $\mathcal{K}(0) = 24/\ell^4$ となり $r^{-12}$ 壁を解消するが、$H^2(r_b) > 0$ が全域で成立するためバウンスを起こせない。
  \item \textbf{Bonanno--Reuter 漸近的安全（AS）計量}：$F(r) = 1 - \frac{2G_0 M r^2}{r^3 + \omega G_0(r + \gamma G_0 M)}$（$\gamma = 9/2$）。原点曲率は $\omega = 1/g_*$ のとき $\mathcal{K}(0) = 2.3717$、$\omega = 118/(15\pi)$ のとき $\mathcal{K}(0) = 0.7561$ と有界化され $r^{-12}$ 壁を解消するが、Hayward と同様に $H^2(r_b) > 0$ のままでバウンスに失敗する。
  \item \textbf{ハイブリッド LMYZ 漸近計量}：正則コア構造と LMYZ の $r^{-4}$ 漸近補正を同時に備える次の計量を導入する：
  \begin{equation}
    F_{\mathrm{hyb},2}(r) = 1 - \frac{2Mr^2}{r^3 + 2\ell^2 M} + \frac{\alpha M^2 r^2}{(r^3 + 2\ell^2 M)^2}.
    \label{eq:fhyb2_w4}
  \end{equation}
  この計量は $r^{-12}$ 特異点壁を完全に解消し、原点 Kretschmann スカラーは
  \begin{equation}
    \mathcal{K}(0) = \frac{3(4\ell^2 - \alpha)^2}{2\ell^8}
  \end{equation}
  と有限値に収まる。さらに $\alpha > 4\ell^2$ の領域で確定的にバウンスを生じ、その最小半径および Kretschmann 跳躍は
  \begin{equation}
    r_{\min} = \left[ M\!\left(\frac{\alpha}{2} - 2\ell^2\right) \right]^{1/3}, \qquad
    \Delta \mathcal{K} = \frac{8(5\alpha^2 - 72\alpha\ell^2 + 288\ell^4)}{3\alpha^2}
  \end{equation}
  で与えられる。この跳躍は $\alpha = 8\ell^2$ で最小値 $4/3$ をとり、LMYZ の普遍的跳躍 $40/3$ から大幅に低減される。代表パラメータ $M=10, \ell=1, \alpha=10$ においては、$r_{\min} = 3.1072$、跳躍 $\Delta\mathcal{K} = 1.8133$、最大曲率 $\max\mathcal{K} = 54.0$ が得られた。
\end{enumerate}

\begin{table}[!htbp]
  \centering
  \caption{Wave 4~\#6：正則コア外部計量3候補の曲率・バウンス・内部地平面表面重力 $\kappa_-$ の比較}
  \label{tab:wave4_regular_core}
  \footnotesize
  \begin{tabularx}{\linewidth}{@{}l L c c c@{}}
    \toprule
    \textbf{外部計量モデル} & \textbf{原点曲率 $\mathcal{K}(0)$ / $r^{-12}$ 壁} & \textbf{バウンス} & \textbf{跳躍 $\Delta\mathcal{K}$} & \textbf{$\kappa_-$ ($M=100$)} \\
    \midrule
    純粋 Hayward & $24/\ell^4$（壁解消） & 不可（$H^2(r_b)>0$） & --- & $0.990$ \\
    Bonanno--Reuter AS ($\gamma=9/2$) & $2.3717$ [$\omega=1/g_*$] / $0.7561$ [$\omega=118/(15\pi)$]（壁解消） & 不可（$H^2(r_b)>0$） & --- & $0.548$ \\
    ハイブリッド $F_{\mathrm{hyb},2}$ & $\frac{3(4\ell^2-\alpha)^2}{2\ell^8}$（壁解消） & 可（$\alpha>4\ell^2$） & 最小 $4/3$（$\alpha=8\ell^2$） & $2.310$ \\
    \bottomrule
  \end{tabularx}
\end{table}

\paragraph{トレードオフと判定（PARTIAL）}
ハイブリッド計量 $F_{\mathrm{hyb},2}$ は $r^{-12}$ 特異点壁と跳躍規模の劇的低減を同時に実現した一方、2つの物理的代償が残る。第一に、コア中心部でのエネルギー条件（WEC/NEC）破れ（$\rho_{\mathrm{eff}}(0) = -0.17905$）である。第二に、内部地平面（コーシー地平面）における\textbf{質量インフレーション（mass inflation）}の危険性であり、$M=100$ での表面重力 $\kappa_-$ は Hayward で $0.990$、AS で $0.548$、ハイブリッド計量で $2.310$ と依然として正かつ顕著な値を示す。したがって Wave 4~\#6 の判定は \textbf{\color{partcol}PARTIAL} とする。

%======================================================================
\section{最前線検証（Wave 5 拡張結果）}
%======================================================================

本節は、Wave 4 のトレードオフ解消および Wave 3 の PARTIAL 項目（1〜4）の拡張検証を担う 5つの最前線タスク（Wave 5）の結果を統合するための専用スロットである。各アンカー位置に後続の検証成果を順次挿入する。

% [WAVE5_AGENT1_INNER_EXTREMAL]
\subsection{内部地平面・極値極限における質量インフレーション検証（挿入予定）}
\noindent{\small\color{gray}（Wave 5 Agent 1 検証結果の統合プレースホルダー）}

% [WAVE5_AGENT2_ROBIN_BACKREACTION]
\subsection{Robin 境界条件と摂動逆反応の評価（挿入予定）}
\noindent{\small\color{gray}（Wave 5 Agent 2 検証結果の統合プレースホルダー）}

% [WAVE5_AGENT3_4D_BDG]
\subsection{4次元湾曲ド・ジッター因果集合 BDG 作用（挿入予定）}
\noindent{\small\color{gray}（Wave 5 Agent 3 検証結果の統合プレースホルダー）}

% [WAVE5_AGENT4_R3_GS_FRG]
\subsection{$R^3$ / Goroff--Sagnotti 項を含む 4D FRG（挿入予定）}
\noindent{\small\color{gray}（Wave 5 Agent 4 検証結果の統合プレースホルダー）}

% [WAVE5_AGENT5_HAPPY_QES]
\subsection{大規模 HaPPY 符号ネットワークと離散 QES（挿入予定）}
\noindent{\small\color{gray}（Wave 5 Agent 5 検証結果の統合プレースホルダー）}

"""

target_anchor = "%======================================================================\n\\section{結論と今後の研究ロードマップ}\n%======================================================================"
assert target_anchor in text, "Target conclusion anchor not found!"

text = text.replace(target_anchor, new_sections + target_anchor, 1)

# Minor update to conclusion to mention Wave 3/4 status
old_concl = "今後の決定的検証ステップは、(1) 離散因果スピンフォームの数値モンテカルロ・テンソルRGによる4次元連続相転移とReuter固定点の一致検証、(2) 非摂動 $SU(2)$ スピンフォーム動力学からのHaarランダム性およびバウンス後衝撃波解消の導出、(3) Simons Observatory・LiteBIRD・LISA・ETおよびBMV重力誘起エンタングルメント実験による直接的な反証テストの3点に集約される。"
new_concl = "本 v2 改訂草稿では、Wave 3 ストレステスト（6項目）により Dirichlet 経路積分の逆ガウス不安定性（\\#5：FAIL）および LMYZ 外部計量の特異点壁・跳躍（\\#6：PARTIAL/FAIL）を特定した上で、Wave 4 において Neumann 境界条件 $p_0=-3i$ によるガウス抑制（\\#5：PASS with trade-off）とハイブリッド正則コア計量 $F_{\\mathrm{hyb},2}$ による跳躍低減（\\#6：PARTIAL）を実証した。今後の決定的検証ステップは、(1) Wave 5 における5つの最前線検証（内部地平面極値化・Robin 逆反応・4D BDG・$R^3$/GS FRG・大規模 HaPPY QES）の統合、(2) 離散因果スピンフォームの数値モンテカルロ・テンソルRGによる4次元連続相転移とReuter固定点の一致検証、(3) Simons Observatory・LiteBIRD・LISA・ETおよびBMV重力誘起エンタングルメント実験による直接的な反証テストの3点に集約される。"
assert old_concl in text, "Target conclusion sentence not found!"
text = text.replace(old_concl, new_concl, 1)

dst_path.write_text(text, encoding="utf-8")
lines = text.splitlines()
print(f"Wrote {dst_path} ({len(lines)} lines, {len(text.encode('utf-8'))} bytes)")
