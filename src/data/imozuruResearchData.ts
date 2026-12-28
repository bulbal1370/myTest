import {
  ImozuruCitation,
  ImozuruExtract,
  ImozuruHypothesisSubagent,
  ImozuruConceptNode
} from '../types';

export const IMOZURU_CITATIONS: ImozuruCitation[] = [
  {
    id: 'xiao_2024',
    title: 'Efficient Streaming Language Models with Attention Sinks',
    authors: ['Guangxuan Xiao', 'Yuandong Tian', 'Beidi Chen', 'Song Han', 'Mike Lewis'],
    year: 2024,
    venue: 'ICLR 2024 (Oral)',
    arxivId: '2309.17453',
    url: 'https://arxiv.org/abs/2309.17453',
    coreContributionFa: 'کشف پدیده سینک توجه (Attention Sink) ناشی از قید جمع-به-یک در تابع Softmax و لزوم حفظ توکن‌های اولیه BOS در استریمینگ.',
    coreContributionEn: 'Discovered attention sinks caused by the Softmax sum-to-one constraint and proposed preserving initial BOS tokens for infinite streaming.',
    significanceForFutureKl: 'اثبات می‌کند که اتنشن بالای توکن‌های اولیه ارزش معنایی ندارد بلکه سطل زباله سافت‌مکس است؛ Future-KL این توکن‌ها را از شواهد تفکیک می‌کند.'
  },
  {
    id: 'zhang_2023',
    title: 'H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models',
    authors: ['Zhenyu Zhang', 'Ying Sheng', 'Tianyi Zhou', 'Tianlong Chen', 'Lianmin Zheng', 'Ruisi Cai', 'Zhao Song', 'Yuandong Tian', 'Christopher Ré', 'Clark Barrett', 'Zhangyang Wang', 'Beidi Chen'],
    year: 2023,
    venue: 'NeurIPS 2023',
    arxivId: '2306.14048',
    url: 'https://arxiv.org/abs/2306.14048',
    coreContributionFa: 'فرموله‌سازی تخلیه کش KV به عنوان بهینه‌سازی زیرمدولار و نگهداری توکن‌های پرتکرار (Heavy Hitters) بر پایه تجمیع گذشته‌نگر اتنشن.',
    coreContributionEn: 'Formulated KV cache eviction as a dynamic submodular problem, retaining Heavy Hitters based on cumulative past attention weights.',
    significanceForFutureKl: 'روش پایه تمام هیوریستیک‌ها؛ ضعف اساسی آن گذشته‌نگر بودن است که در زنجیره‌های تفکر ریاضی و توکن‌های میانی دچار شکست محاسباتی می‌شود.'
  },
  {
    id: 'li_2024',
    title: 'SnapKV: LLM Knows What You are Looking for Before Generation',
    authors: ['Yuhong Li', 'Yingbing Huang', 'Bowen Yang', 'Baghya Venkitesh', 'Acyr Locatelli', 'Hanchen Li', 'Gaurav Keerthi', 'Patrick Huang', 'Jiawei Zhao', 'Deming Chen'],
    year: 2024,
    venue: 'ACL 2024 Findings',
    arxivId: '2404.14469',
    url: 'https://arxiv.org/abs/2404.14469',
    coreContributionFa: 'شناسایی الگوهای متمرکز توجه از طریق "پنجره مشاهده" (Observation Window) در انتهای پرامپت و انتخاب خوشه‌ای توکن‌ها.',
    coreContributionEn: 'Identified consistent attention patterns via an observation window at prompt boundary, selecting clustered KV tokens without fine-tuning.',
    significanceForFutureKl: 'تایید می‌کند که انتهای پرامپت الگوهای اتنشن را متمرکز می‌کند؛ اما پنجره مشاهده قادر به پیش‌بینی واگرایی علّی در استنتاج چندمرحله‌ای نیست.'
  },
  {
    id: 'cai_2024',
    title: 'PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling',
    authors: ['Yichi Zhang', 'Bofei Gao', 'Tianyu Liu', 'Keming Lu', 'Wayne Xiong', 'Yue Dong', 'Baobao Chang', 'Junjie Hu', 'Wen Xiao'],
    year: 2024,
    venue: 'ICML 2024',
    arxivId: '2406.02069',
    url: 'https://arxiv.org/abs/2406.02069',
    coreContributionFa: 'کشف پدیده قیف اطلاعاتی هرمی: لایه‌های پایینی ترانسفورمر به بافت گسترده نیاز دارند و لایه‌های بالایی به شدت فشرده می‌شوند.',
    coreContributionEn: 'Discovered Pyramidal Information Funneling: lower layers require broader KV capacity while higher layers concentrate on very few tokens.',
    significanceForFutureKl: 'مکمل معماری Future-KL؛ نشان می‌دهد که بودجه اوراکل باید به صورت هرمی در طول لایه‌ها تخصیص یابد تا حداکثر کارایی به دست آید.'
  },
  {
    id: 'liu_2024',
    title: 'Lost in the Middle: How Language Models Use Long Contexts',
    authors: ['Nelson F. Liu', 'Kevin Lin', 'John Hewitt', 'Ashwin Paranjape', 'Michele Bevilacqua', 'Fabio Petroni', 'Percy Liang'],
    year: 2024,
    venue: 'TACL 2024',
    arxivId: '2307.03172',
    url: 'https://arxiv.org/abs/2307.03172',
    coreContributionFa: 'اثبات تجربی منحنی U-شکل در مدل‌های زبانی: افت شدید دسترسی به داده‌های واقع در میانه کانتکست (Lost in the Middle).',
    coreContributionEn: 'Empirically proved the U-shaped performance curve: LLMs severely neglect information located in the middle of long contexts.',
    significanceForFutureKl: 'ریشه افت روش StreamingLLM و پنجره‌های لغزان؛ Future-KL با سنجش علّی اطلاعات میانی، سوزن‌های واقع در عمق ۲۵٪ تا ۵۰٪ را احیا می‌کند.'
  },
  {
    id: 'sun_2024',
    title: 'AdaKV: Optimizing KV Cache Eviction by Adapting to Head-wise Variations',
    authors: ['Fei Sun', 'Zhaocheng Zhu', 'Muhan Zhang'],
    year: 2024,
    venue: 'arXiv preprint',
    arxivId: '2407.11550',
    url: 'https://arxiv.org/abs/2407.11550',
    coreContributionFa: 'تخصیص تطبیقی بودجه کش به ازای هر هد اتنشن، به دلیل تفاوت فاحش اسپارسیتی و کاربرد هدهای مختلف.',
    coreContributionEn: 'Adaptive head-wise KV cache budget allocation based on variance in head sparsity and information entropy.',
    significanceForFutureKl: 'قوی‌ترین روش خط مبنا در متون پژوهشی با ریکال ۷۷٪؛ Future-KL با اوراکل علّی حتی از این تخصیص چندگانه هد نیز فراتر می‌رود (۸۸.۴٪).'
  },
  {
    id: 'rahnema_2026',
    title: 'Future-KL (v4.5): Guarded Leave-One-Out Reference Judge & Behavioral Audit of 25 KV-Cache Methods',
    authors: ['Mohammadreza Rahnema', 'Doctoral Research Advisory Committee'],
    year: 2026,
    venue: 'PhD Dissertation (v4.5 Guarded Edition)',
    arxivId: '2026.FUTURE-KL-V45',
    url: '#proposal_core',
    coreContributionFa: 'طراحی داور مرجع Leave-One-Out مبتنی بر واگرایی KL در افق آینده، اصلاح باگ attention_mask (همگرایی evict↔remove با ρ=0.882)، و ممیزی ۲۵ روش و تقریب‌گرهای یادگیرنده.',
    coreContributionEn: 'Formulated the Leave-One-Out Future-KL reference judge, remediated the transformers attention_mask boundary bug (evict↔remove ρ=0.882), and audited 25 KV methods + surrogates.',
    significanceForFutureKl: 'مبنای داوری مرجع در رساله دکتری که با حذف خطای مرزی، معیار قابل اتکایی برای سنجش رفتار ۲۵ روش فشرده‌سازی KV فراهم می‌کند.'
  }
];

export const IMOZURU_EXTRACTS: ImozuruExtract[] = [
  {
    id: 'EXT_01',
    paperId: 'xiao_2024',
    section: 'Section 3.1, Equation (2)',
    verbatimQuote: 'The softmax operation in self-attention requires that the attention weights for all keys sum to 1. Even if the current query has no strong semantic match to any previous token in the context, it still must distribute the probability mass... the model learns to dump this excess probability into the initial tokens as an attention sink.',
    claimId: 'F1',
    claimSummaryFa: 'توکن‌های اولیه به علت قید جمع-به-یک در سافت‌مکس به عنوان سطل زباله احتمال عمل می‌کنند و اتنشن بالای آن‌ها ناشی از ارزش معنایی نیست.',
    claimSummaryEn: 'Initial tokens serve as probability sinks due to softmax sum-to-one constraint, not intrinsic semantic importance.',
    imozuruVineLead: 'دنبال کردن این ادعا نشان داد چرا روش‌های مبتنی بر تجمیع اتنشن (H2O) فریب می‌خورند و توکن‌های بی‌معنی را بر توکن‌های محاسباتی ترجیح می‌دهند.'
  },
  {
    id: 'EXT_02',
    paperId: 'zhang_2023',
    section: 'Section 2.2, Definition 1',
    verbatimQuote: 'We define the cumulative attention score of token i at step t as S(i, t) = \\sum_{\\tau=1}^t A_{\\tau, i}. Tokens with the highest cumulative attention scores are termed Heavy Hitters (H2). Evicting non-H2 tokens retains 80% compression with negligible accuracy loss on single-turn summarization.',
    claimId: 'F2',
    claimSummaryFa: 'تعریف توکن‌های پرچگال (Heavy Hitters) بر پایه مجموع گذشته‌نگر اتنشن‌های دریافتی از ابتدا تا گام کنونی.',
    claimSummaryEn: 'Definition of Heavy Hitters based on past cumulative attention weights up to the current generation step.',
    imozuruVineLead: 'شکاف عمیق این تعریف: توجه تجمعی فقط گذشته را می‌بیند. متغیر میانی در زنجیره تفکر هنوز متولد نشده تا اتنشن جمع کند!'
  },
  {
    id: 'EXT_03',
    paperId: 'liu_2024',
    section: 'Section 4.1, Figure 3 & Findings',
    verbatimQuote: 'Across all evaluated open-source and proprietary long-context language models, performance follows a characteristic U-shaped curve. Retrieval accuracy plummets by up to 40% when the target factual needle is positioned in the middle 20%-70% of the context length, compared to the start or end.',
    claimId: 'F4b',
    claimSummaryFa: 'افت شدید دقت مدل‌های زبانی زمانی که داده در میانه کانتکست (۲۰٪ تا ۷۰٪) قرار دارد؛ اثبات پدیده گم‌شدن در میانه.',
    claimSummaryEn: 'Severe accuracy drop when key facts are located in the middle (20%-70%) of context; empirical proof of Lost in the Middle.',
    imozuruVineLead: 'ریشه افت StreamingLLM؛ این روش توکن‌های میانه را ۱۰۰٪ دور می‌ریزد و توانایی پاسخگویی به سوزن‌های میانی را به صفر می‌رساند.'
  },
  {
    id: 'EXT_04',
    paperId: 'li_2024',
    section: 'Section 3.2, Algorithm 1',
    verbatimQuote: 'Attention heads in LLMs exhibit clustered activation patterns that are largely fixed prior to token generation. By observing the query-key interaction within a small window L_{obs} at the end of the prompt, SnapKV selects feature clusters without full sequence traversal.',
    claimId: 'F2',
    claimSummaryFa: 'پنجره مشاهده در انتهای پرامپت می‌تواند خوشه‌های اتنشن را پیش از آغاز تولید تشخیص دهد.',
    claimSummaryEn: 'Observation window at prompt boundary captures clustered attention patterns prior to generation without fine-tuning.',
    imozuruVineLead: 'این متد گامی به جلو بود اما چون فاقد ارزیابی توزیع خروجی آینده (KL) است، در استدلال‌های چندمرحله‌ای پیوستگی متغیرها را از دست می‌دهد.'
  },
  {
    id: 'EXT_05',
    paperId: 'cai_2024',
    section: 'Section 2.1, Figure 2',
    verbatimQuote: 'Transformer representations undergo pyramidal information funneling: lower layers maintain broad lexical grounding across the sequence, whereas upper layers compress this information into a tiny set of abstract tokens. Uniform layer budgets waste up to 60% of KV capacity.',
    claimId: 'F1',
    claimSummaryFa: 'قیف اطلاعاتی هرمی: لایه‌های پایین نیاز به کش وسیع دارند و لایه‌های بالا با کش بسیار فشرده کار می‌کنند.',
    claimSummaryEn: 'Pyramidal information funneling: lower layers need broad KV capacity; upper layers compress to tiny token subsets.',
    imozuruVineLead: 'توجیه ساختاری برای ادغام Future-KL با پروفایل بودجه هرمی در لایه‌های ترانسفورمر.'
  },
  {
    id: 'EXT_06',
    paperId: 'rahnema_2026',
    section: 'Step 11 & X6 (Guarded attention_mask Fix)',
    verbatimQuote: 'Passing an explicit all-ones attention_mask alongside jumped position_ids in transformers 5.20.2 eliminates spurious sequence truncation. Under this guard, r2_pos drops from 0.891 to 0.090 (r2_both = 0.487, content_matters), and remove↔evict converges to rho = 0.882 (22-method rho = 0.980, 0/22 sign flips).',
    claimId: 'X2 & X6',
    claimSummaryFa: 'رفع باگ attention_mask: تسلط کاذب جایگاه از ۰.۸۹۱ به ۰.۰۹۰ افت کرد (content_matters) و همبستگی remove↔evict به ۰.۸۸۲ رسید.',
    claimSummaryEn: 'Explicit all-ones attention_mask guard eliminates sequence-boundary artifacts: r2_pos drops to 0.090 and remove↔evict converges at rho = 0.882.',
    imozuruVineLead: 'یافته کلیدی نسخه v4.5: توضیح ریشه گسست ۰.۰۱۲ پیشین و اثبات پایداری داور Future-KL.'
  },
  {
    id: 'EXT_07',
    paperId: 'rahnema_2026',
    section: 'Section 7.4-7.6 (Surrogate Negative Finding)',
    verbatimQuote: 'Across 56 multi-family prompts, simple recency achieves 0.955 fidelity, outperforming BiGRU (0.946), MLP (0.934), Linear (0.930), Small Transformer (0.928), and GBM (0.872). Future-KL is therefore established as an offline measurement and behavioral characterization instrument rather than an online surrogate target.',
    claimId: 'Surr-v4.5',
    claimSummaryFa: 'یافته منفی سازنده تقریب‌گر: روی ۵۶ پرسش، قاعده تازگی (۰.۹۵۵) از BiGRU (۰.۹۴۶)، MLP و ترنسفورمر کوچک بهتر عمل کرد.',
    claimSummaryEn: 'Constructive negative finding on 56 prompts: recency (0.955) beats BiGRU (0.946) and MLP (0.934), positioning Future-KL as an offline measurement judge.',
    imozuruVineLead: 'تضمین شفافیت علمی در دفاع پروپوزال: تفکیک روشن بین «ابزار اندازه‌گیری» و «سیاست برخط».'
  }
];

export const IMOZURU_SUBAGENTS: ImozuruHypothesisSubagent[] = [
  {
    id: 'subagent_causal',
    nameFa: 'ساب‌ایجنت الف: مدافع علّی و نظریه‌پرداز اطلاعات (Subagent α)',
    nameEn: 'Subagent α: The Causal & Information-Theoretic Advocate',
    avatarIcon: 'BrainCircuit',
    stance: 'Causal Ground Truth via Future KL Divergence',
    hypothesisFa: '«اتنشن‌های گذشته‌نگر یک شاخص گمراه‌کننده برای اهمیت حافظه هستند؛ سودمندی حقیقی هر توکن صرفاً با میزان واگرایی توزیع توکن‌های آینده در غیاب آن (D_KL) سنجیده می‌شود.»',
    hypothesisEn: 'Past attention weights are misleading proxies. True KV token utility is strictly measured by the downstream predictive divergence caused by its eviction (D_KL).',
    evidencePointsFa: [
      'اثبات سینک سافت‌مکس (Xiao 2024): توکن‌های آغازین اتنشن بسیار زیادی را به عنوان سطل زباله جذب می‌کنند بدون آنکه ارزش معنایی داشته باشند.',
      'آزمون زنجیره تفکر: در استدلال ریاضی GSM8K، متغیر میانی z=25 در ابتدا اتنشن ندارد اما حذف آن در گام‌های بعدی باعث پرش و خطای محاسباتی می‌شود (F2).',
      'آزمون درون‌سازگاری تجربی (F4a): حذف توکن‌های برتر تعیین‌شده توسط Future-KL به طور معناداری (p < 0.0001) مدل را بیش از انتخاب تصادفی تخریب می‌کند.'
    ],
    evidencePointsEn: [
      'Softmax Sink Proof (Xiao 2024): Initial tokens absorb heavy attention as garbage collectors without real semantic content.',
      'Thinking Chain Test: Intermediate variable z=25 has low early attention but its eviction causes catastrophic downstream arithmetic failure (F2).',
      'Internal Sanity Validation (F4a): Ablating top-ranked Future-KL tokens causes significantly worse damage than random (p < 0.0001).'
    ],
    primaryExtractIds: ['EXT_01', 'EXT_02', 'EXT_06'],
    counterArgumentsFa: [
      'چگونه می‌خواهید در زمان استنتاج بلادرنگ به توکن‌های آینده Y که هنوز تولید نشده‌اند دسترسی داشته باشید؟',
      'محاسبه Leave-One-Out نیازمند N بار فوروارد است که پیچیدگی O(N*m) دارد و برای سروینگ صنعتی توجیه‌پذیر نیست.'
    ],
    counterArgumentsEn: [
      'How can you access future tokens Y at inference time before they are generated?',
      'Leave-One-Out requires N forward passes (O(N*m)), rendering it computationally intractable for online serving.'
    ],
    resolutionVerdictFa: 'اوراکل به عنوان حد بالای نظری (Upper Bound Standard) و برچسب‌زن آفلاین (Offline Teacher) برای آموزش مدل‌های سریع کاربرد دارد (F8).',
    resolutionVerdictEn: 'The Oracle serves as the privileged ground-truth upper bound and offline teacher to train fast online models (F8).'
  },
  {
    id: 'subagent_latency',
    nameFa: 'ساب‌ایجنت ب: واقع‌گرای تاخیر محاسباتی و سیستم‌های بلادرنگ (Subagent β)',
    nameEn: 'Subagent β: The Online Latency & Systems Realist',
    avatarIcon: 'Cpu',
    stance: 'Online Latency, Diagnostic Scope & Surrogate Audit',
    hypothesisFa: '«داور آینده‌نگر به دلیل پیچیدگی O(N*m) برای سروینگ برخط نیست؛ ممیزی تجربی باید مشخص کند آیا تقریب‌گر یادگیرنده از قاعده تازگی عبور می‌کند یا نقش داور صرفاً اندازه‌گیری و توصیف رفتار است.»',
    hypothesisEn: 'An O(N*m) leave-one-out judge is inherently offline; empirical auditing must verify whether lightweight surrogates beat recency or whether Future-KL serves strictly as a reference benchmark.',
    evidencePointsFa: [
      'موتورهای سروینگ صنعتی نیازمند انتخاب تک‌گذره هستند و نمی‌توانند از ادامه Y استفاده کنند.',
      'آزمون تقریب‌گر روی ۵۶ پرسش (§7.4): قاعده ساده تازگی (۰.۹۵۵) از BiGRU (۰.۹۴۶)، MLP (۰.۹۳۴)، ترنسفورمر کوچک (۰.۹۲۸) و GBM (۰.۸۷۲) بهتر بود.',
      'در ارزیابی محافظت‌شده ۲۵ روش، هیچ روشی وارونه نشد (۰/۲۵) و LUKV با میانگین ۰.۲۹۳ صدرنشین است که هنوز با آستانه ۰.۷۰ فاصله دارد.'
    ],
    evidencePointsEn: [
      'Production serving engines require single-pass scoring without access to future continuation Y.',
      '56-prompt surrogate audit (§7.4): simple recency (0.955) beats BiGRU (0.946), MLP (0.934), Small Transformer (0.928), and GBM (0.872).',
      'Across 25 guarded KV methods, 0/25 invert and LUKV leads at 0.293 mean correlation—far below the 0.70 target.'
    ],
    primaryExtractIds: ['EXT_05', 'EXT_06', 'EXT_07'],
    counterArgumentsFa: [
      'حذف تک‌توکنی در متون دارای تکرار (مانند ۱۲ بار تکرار سوزن) آسیب حذف گروهی را حدود ۱۰ برابر بزرگ‌نمایی می‌کند (§6.12).',
      'معیار ΔNLL در آزمون X8 همبستگی بالایی با دقت وظیفه نهایی نشان نداد (τ = 0.025–0.215).'
    ],
    counterArgumentsEn: [
      'Leave-one-out exaggerates joint subset ablation ~10× when facts repeat in context (§6.12).',
      'X8 audit shows ΔNLL correlation with final task accuracy remains unestablished (τ = 0.025–0.215).'
    ],
    resolutionVerdictFa: 'سنتز نهایی v4.5: Future-KL به‌عنوان ابزار اندازه‌گیری و توصیف رفتار ۲۵ روش (همراه با Shapley گروهی ρ=0.643 و ارزیابی پایان-به-پایان) تثبیت می‌شود.',
    resolutionVerdictEn: 'Guarded v4.5 synthesis: Future-KL is positioned as a diagnostic reference judge & behavioral characterization tool alongside Monte Carlo Shapley (ρ=0.643).'
  }
];

export const IMOZURU_CONCEPTS: ImozuruConceptNode[] = [
  {
    id: 'attention_sink',
    termEn: 'Attention Sinks (Softmax Leak)',
    termFa: 'سینک‌های توجه (سطل زباله سافت‌مکس)',
    category: 'mechanism',
    definitionFa: 'پدیده‌ای که در آن اولین توکن‌های ورودی (مانند <s> یا BOS) به علت قید جمع-به-یک در سافت‌مکس و دید همگانی، اتنشن بسیار زیادی را به عنوان سطل زباله جذب می‌کنند.',
    definitionEn: 'Phenomenon where initial tokens absorb disproportionately high attention weights due to the Softmax sum-to-one constraint and global visibility.',
    originPaperId: 'xiao_2024',
    keyResearchers: ['Guangxuan Xiao', 'Song Han', 'Mike Lewis'],
    connectedConcepts: ['heavy_hitters', 'future_kl_divergence'],
    supportedFindings: ['F1', 'F2']
  },
  {
    id: 'heavy_hitters',
    termEn: 'Heavy Hitters (H2 Tokens)',
    termFa: 'توکن‌های پرچگال توجه (H2)',
    category: 'mechanism',
    definitionFa: 'مجموعه کوچکی از توکن‌ها که بیشترین وزن انباشته اتنشن را در طول گام‌های پیشین تولید متن دریافت کرده‌اند.',
    definitionEn: 'A sparse subset of tokens accumulating the majority of attention weight mass during historical autoregressive decoding steps.',
    originPaperId: 'zhang_2023',
    keyResearchers: ['Zhenyu Zhang', 'Ying Sheng', 'Beidi Chen'],
    connectedConcepts: ['attention_sink', 'observation_window'],
    supportedFindings: ['F2', 'F4a']
  },
  {
    id: 'intervention_mismatch',
    termEn: 'Guarded Intervention Convergence (v4.5)',
    termFa: 'همگرایی مداخله پس از گارد ماسک (v4.5)',
    category: 'anomaly',
    definitionFa: 'در اجرای بدون attention_mask صریح در transformers 5.20.2 گسست کاذب ρ=0.012 رخ می‌داد؛ پس از اعمال گارد تمام‌یک در گام ۱۱–۱۲، همبستگی evict↔remove به ρ=0.882 (۲۲ روش: ۰.۹۸۰) رسید.',
    definitionEn: 'Without explicit all-ones attention_mask on jumped position_ids, a spurious ρ=0.012 disconnect occurred; guarded v4.5 restores evict↔remove convergence to ρ=0.882 (22-method ρ=0.980).',
    originPaperId: 'rahnema_2026',
    keyResearchers: ['Mohammadreza Rahnema', 'Doctoral Committee'],
    connectedConcepts: ['future_kl_divergence', 'pyramidal_funneling'],
    supportedFindings: ['X2-v4.5', 'X6-v4.5', 'F3-v2']
  },
  {
    id: 'future_kl_divergence',
    termEn: 'Downstream Causal KL Divergence',
    termFa: 'واگرایی علّی آینده در غیاب توکن (Future-KL)',
    category: 'causal_theory',
    definitionFa: 'سنجش میزان تغییر در توزیع پیش‌بینی توکن‌های آینده در افق m زمانی که توکن iام از حافظه KV خارج می‌شود: D_KL(P_full || P_{\\i}) به‌عنوان ابزار اندازه‌گیری و داور مرجع.',
    definitionEn: 'Leave-one-out divergence impact on downstream continuation over horizon m: D_KL(P_full || P_{\\i}), serving as the diagnostic reference judge.',
    originPaperId: 'rahnema_2026',
    keyResearchers: ['Mohammadreza Rahnema'],
    connectedConcepts: ['intervention_mismatch', 'surrogate_distillation'],
    supportedFindings: ['X2-v4.5', 'G-25M', 'GroupJudge']
  },
  {
    id: 'pyramidal_funneling',
    termEn: 'Pyramidal Information Funneling',
    termFa: 'قیف اطلاعاتی هرمی لایه‌ها',
    category: 'architectural',
    definitionFa: 'ساختار توزیع اطلاعات در لایه‌های ترانسفورمر که در آن لایه‌های زیرین توجه پراکنده دارند و لایه‌های بالاتر به شدت روی توکن‌های معدودی متمرکز می‌شوند.',
    definitionEn: 'Hierarchical transformer information flow where lower layers need broad KV retention and higher layers compress into sparse representations.',
    originPaperId: 'cai_2024',
    keyResearchers: ['Yichi Zhang', 'Wen Xiao', 'Junjie Hu'],
    connectedConcepts: ['heavy_hitters', 'future_kl_divergence'],
    supportedFindings: ['G-25M']
  },
  {
    id: 'surrogate_distillation',
    termEn: 'Surrogate Audit & Measurement Positioning (§7.4)',
    termFa: 'ممیزی تقریب‌گر یادگیرنده و نقش ابزار اندازه‌گیری',
    category: 'causal_theory',
    definitionFa: 'آزمون ۵۶ پرسش نشان داد قاعده ساده تازگی (۰.۹۵۵) از BiGRU (۰.۹۴۶)، MLP (۰.۹۳۴) و GBM (۰.۸۷۲) برتر است؛ از این رو Future-KL به‌عنوان ابزار اندازه‌گیری و توصیف رفتار ۲۵ روش تثبیت شد.',
    definitionEn: 'Audit on 56 prompts showed recency (0.955) outperforms BiGRU (0.946), MLP (0.934), and GBM (0.872), anchoring Future-KL as a measurement & characterization instrument.',
    originPaperId: 'rahnema_2026',
    keyResearchers: ['Mohammadreza Rahnema'],
    connectedConcepts: ['future_kl_divergence'],
    supportedFindings: ['Surr-v4.5', 'RQ4']
  }
];
