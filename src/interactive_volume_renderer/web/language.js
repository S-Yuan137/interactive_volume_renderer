(() => {
  'use strict';

  const storageKey = 'volvis.language';
  const translations = {
    'Interactive Volume Renderer': '交互式体积渲染器',
    'drag to rotate · scroll to zoom · space to play/pause · −/+ dwell': '拖动旋转 · 滚轮缩放 · 空格播放或暂停 · −/+ 调整停留时间',
    '1/2/3 axis views · R reset · B box and ticks · H hide controls': '1/2/3 轴向视图 · R 重置 · B 线框与刻度 · H 隐藏控件',
    'Shorten time between resolution nodes': '缩短每档停留时间',
    'Lengthen time between resolution nodes': '延长每档停留时间',
    'drag · scroll ·': '拖动旋转 · 滚轮缩放 ·',
    'space': '空格',
    'pause ·': '暂停 ·',
    'speed ·': '速度 ·',
    'axis views ·': '坐标轴视角 ·',
    'spin ·': '自动旋转 ·',
    'reset': '重置',
    'field ·': '磁场 ·',
    'seeds ·': '种子点 ·',
    'canvas/subcube bounds ·': '画布/子块边界 ·',
    'opacity ·': '不透明度 ·',
    'hide controls ·': '隐藏控件 ·',
    'Opacity controls': '不透明度控制',
    'opacity': '不透明度',
    'opacity curve': '不透明度曲线',
    'Opacity preset': '不透明度预设',
    'PyVista sigmoid_3 · diffuse': 'PyVista sigmoid_3 · 柔和',
    'PyVista sigmoid_5 · balanced': 'PyVista sigmoid_5 · 均衡',
    'PyVista sigmoid · contrast': 'PyVista sigmoid · 高对比',
    'onion shells': '洋葱壳层',
    'custom · saved': '自定义 · 已保存',
    'Drag points; double-click to add; right-click an interior point to remove.': '拖动控制点；双击添加；右键点击内部控制点删除。',
    'scalar value → optical opacity': '标量值 → 光学不透明度',
    'density colormap': '密度色图',
    'intensity colormap': '强度色图',
    'export config': '导出显示设置',
    'import config': '导入显示设置',
    'Magnetic field controls': '磁场控制',
    'magnetic field and bounds': '磁场与边界',
    'B-field streamlines · z-up': '磁场流线 · Z 轴向上',
    'seed points': '种子点',
    'B colormap': '磁场色图',
    'canvas3d evolution AABB': '演化区域包围盒',
    'current subcube bounds': '当前子块包围盒',
    'velocity bins and thermal motion': '速度分箱与热运动',
    'observed PPV metadata': '观测 PPV 元数据',
    'Observed PPV metadata and velocity reference': '观测 PPV 元数据与速度参考',
    'emitter': '辐射分子',
    'molecular mass (amu)': '分子质量（amu）',
    'v-center reference (km/s)': 'v 中心参考速度（km/s）',
    'custom': '自定义',
    'minimum bin width ': '最小分箱宽度 ',
    'spectral line not in FITS header': 'FITS 头中未记录谱线',
    'temperature': '温度',
    'temperature (K)': '温度（K）',
    'thermal ±3σ': '热展宽 ±3σ',
    '12CO · 27.994915 amu': '12CO · 27.994915 amu',
    'HI · 1.00794 amu': 'HI · 1.00794 amu',
    'Thermal σ 0 km/s · thermal motion disabled': '热速度 σ 0 km/s · 热运动已关闭',
    'diagnostics': '性能信息',
    'Animation playback controls': '动画播放控制',
    'playback': '播放控制',
    'spectral resolution': '速度分辨率',
    'evolution view': '演化视图',
    'Evolution view': '演化视图',
    'Animation frame': '动画帧',
    'Velocity bin width': '速度分箱宽度',
    'Displayed speed; 1× equals the former displayed 0.75× speed. Keyboard −/+ changes one 0.25× step.': '显示速度；1× 对应旧版显示的 0.75×。快捷键 −/+ 每次调整 0.25×。',
    'Displayed speed. For PPV pseudo-time, 1× holds each spectral resolution for one second. Keyboard −/+ changes dwell time.': '显示速度。PPV 伪时间下，1× 表示每档速度分辨率停留一秒。快捷键 −/+ 调整停留时间。',
    'speed': '速度',
    'hold': '停留',
    'Decrease playback speed': '降低播放速度',
    'Playback speed': '播放速度',
    'Increase playback speed': '提高播放速度',
    'VR mode: off': 'VR 模式：关闭',
    'VR mode: on': 'VR 模式：开启',
    'depth': '景深',
    'fullscreen': '全屏',
    'Switch to Chinese': '切换至中文',
    'Switch to English': '切换至英文',
    'loading volume_config.json…': '正在加载体积数据…',
    'loading viewer configuration…': '正在加载查看器设置…',
    'loading video…': '正在加载体积视频…',
    'Loading velocity bins…': '正在加载速度分箱…',
    'Loading bin resolution…': '正在加载分箱分辨率…',
    'channel spacing used as a conservative minimum-resolution assumption': '以通道间距作为保守的最低分辨率假设',
    'native spectral FWHM supplied by the user': '使用用户指定的原生光谱 FWHM',
    'native spectral FWHM': 'FITS 头中的原生光谱 FWHM',
    'configuration exported · saved locally': '显示设置已导出 · 已保存到本地',
    'configuration imported · reloading viewer…': '显示设置已导入 · 正在重新加载…',
    'click volume or press space to start': '点击体积或按空格开始播放',
  };

  const fragments = Object.entries({
    'instrument FWHM unknown · native sampling': '仪器 FWHM 未知 · 采用原生采样间距',
    'spectral line not in FITS header': 'FITS 头中未记录谱线',
    ' bins, bin width = ': ' 个分箱，分箱宽度 = ',
    'PNG resolution frames': 'PNG 分辨率节点',
    'v=0 at ': 'v=0 位于 ',
    ' bins': ' 个分箱',
    ' bin width': ' 分箱宽度',
    'minimum bin width ': '最小分箱宽度 ',
    'channel spacing used as a conservative minimum-resolution assumption': '以通道间距作为保守的最低分辨率假设',
    'native spectral FWHM supplied by the user': '使用用户指定的原生光谱 FWHM',
    'native spectral FWHM': 'FITS 头中的原生光谱 FWHM',
    'hold · ': '每档停留 · ',
    ' s/node': ' 秒/档',
    'Thermal σ ': '热速度 σ ',
    ' · thermal motion disabled': ' · 热运动已关闭',
    ' · ±3σ shown on axis': ' · 轴上标记 ±3σ',
    ' km/s': ' km/s',
    'loading ': '正在加载 ',
    'saved locally': '已保存到本地',
    'max α ': '最大 α ',
    'custom': '自定义',
    'display ': '显示 ',
    'atlas ': '图集 ',
    'MP/frame': '百万像素/帧',
    'ray ': '射线 ',
    'frame ': '帧 ',
    'global ': '全局帧 ',
    'snap ': '快照 ',
    'paused': '已暂停',
    'pause': '暂停',
    'hold · ': '每档停留 · ',
    ' s/node': ' 秒/档',
    'playing': '播放中',
    'ready': '就绪',
    'scrubbing': '正在定位',
    'seeking': '正在跳转',
  }).sort((left, right) => right[0].length - left[0].length);

  const textSources = new WeakMap();
  const attributeSources = new WeakMap();
  const buttons = [...document.querySelectorAll('[data-language-toggle]')];
  const originalTitle = document.title;
  const browserLanguage = (navigator.language || 'en').toLowerCase().startsWith('zh') ? 'zh' : 'en';
  let language = browserLanguage;
  try {
    const saved = localStorage.getItem(storageKey);
    if (saved === 'zh' || saved === 'en') language = saved;
  } catch { /* The language control still works when storage is unavailable. */ }

  function translate(source) {
    if (language === 'en') return source;
    const trimmed = source.trim();
    if (Object.prototype.hasOwnProperty.call(translations, trimmed)) {
      return source.replace(trimmed, translations[trimmed]);
    }
    return fragments.reduce((text, [english, chinese]) => text.split(english).join(chinese), source);
  }

  function translateText(node) {
    if (node.parentElement?.closest('script, style, [data-language-toggle]')) return;
    const current = node.nodeValue;
    const saved = textSources.get(node);
    const source = saved?.rendered === current ? saved.source : current;
    const rendered = translate(source);
    textSources.set(node, { source, rendered });
    if (rendered !== current) node.nodeValue = rendered;
  }

  function translateAttributes(element) {
    if (element.matches('[data-language-toggle]')) return;
    let saved = attributeSources.get(element);
    if (!saved) { saved = new Map(); attributeSources.set(element, saved); }
    for (const name of ['title', 'aria-label', 'alt']) {
      if (!element.hasAttribute(name)) continue;
      const current = element.getAttribute(name);
      const previous = saved.get(name);
      const source = previous?.rendered === current ? previous.source : current;
      const rendered = translate(source);
      saved.set(name, { source, rendered });
      if (rendered !== current) element.setAttribute(name, rendered);
    }
  }

  function visit(root) {
    if (root.nodeType === Node.TEXT_NODE) { translateText(root); return; }
    if (root.nodeType !== Node.ELEMENT_NODE || root.matches('script, style')) return;
    translateAttributes(root);
    root.querySelectorAll('[title], [aria-label], [alt]').forEach(translateAttributes);
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) translateText(walker.currentNode);
  }

  const observer = new MutationObserver(records => {
    observer.disconnect();
    const changed = new Set();
    for (const record of records) {
      if (record.type === 'childList') record.addedNodes.forEach(node => changed.add(node));
      else changed.add(record.target);
    }
    changed.forEach(visit);
    observer.observe(document.body, {
      childList: true, subtree: true, characterData: true,
      attributes: true, attributeFilter: ['title', 'aria-label', 'alt'],
    });
  });

  function renderLanguage() {
    observer.disconnect();
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en';
    document.title = translate(originalTitle);
    visit(document.body);
    for (const button of buttons) {
      button.textContent = language === 'zh' ? 'English' : '中文';
      button.lang = language === 'zh' ? 'en' : 'zh-CN';
      button.setAttribute('aria-label', language === 'zh' ? 'Switch to English' : 'Switch to Chinese');
    }
    observer.observe(document.body, {
      childList: true, subtree: true, characterData: true,
      attributes: true, attributeFilter: ['title', 'aria-label', 'alt'],
    });
    window.dispatchEvent(new Event('volvis-languagechange'));
  }

  buttons.forEach(button => button.addEventListener('click', () => {
    language = language === 'zh' ? 'en' : 'zh';
    try { localStorage.setItem(storageKey, language); } catch { /* The current page still switches language. */ }
    renderLanguage();
  }));
  window.addEventListener('storage', event => {
    if (event.key === storageKey && (event.newValue === 'zh' || event.newValue === 'en')) {
      language = event.newValue;
      renderLanguage();
    }
  });
  renderLanguage();
})();
