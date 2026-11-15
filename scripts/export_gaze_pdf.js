// Xuất outputs/slide_gaze_cases.html sang PDF theo GIAO DIỆN của bản Canva "Báo cáo 15/10"
// (~/Downloads/Bản sao của Báo cáo 210.pdf): giữ nguyên trang bìa, mỗi slide HTML thành một trang nội dung với
// header kiểu Canva — tiêu đề Noto Sans Bold #1C4587, gạch ngang #1A4E91 dày 10 px ở y 125–134, lề trái 101 px,
// nền #FAF9F5, trang 1440 × 810 pt (1920 × 1080 px). Nội dung vector (bảng, SVG, đường nối) giữ nguyên; bỏ thanh cuộn
// để hiện đủ, quá cao thì thu nhỏ cả khối nội dung cho vừa trang.
//
//   node scripts/export_gaze_pdf.js <html> <thư mục tạm> <pdf mẫu> <pdf ra>
const { chromium } = require(process.env.HOME + '/.npm/_npx/e41f203b7505f1fb/node_modules/playwright-core');
const { execFileSync } = require('child_process');
const path = require('path');

const TITLES = [
  'Kết quả thử nghiệm: 3 mode của kênh Gaze',
  'Lời diễn giải của agent · trẻ #3 (ADHD)',
  'Đối chiếu ánh nhìn với lời giải thích · trẻ #3',
  'Đối chiếu đồng tử với lời giải thích · trẻ #3',
  'Lời diễn giải của agent · trẻ #18 (ADHD)',
  'Đối chiếu ánh nhìn với lời giải thích · trẻ #18',
  'Đối chiếu đồng tử với lời giải thích · trẻ #18',
  'Lời diễn giải của agent · trẻ #30 (Ctrl)',
  'Đối chiếu ánh nhìn với lời giải thích · trẻ #30',
  'Đối chiếu đồng tử với lời giải thích · trẻ #30',
];

(async () => {
  const [html, tmp, template, out] = process.argv.slice(2);
  const b = await chromium.launch({ executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome' });
  const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
  await p.goto('file://' + path.resolve(html) + '#1');
  await p.waitForTimeout(1500);
  await p.emulateMedia({ media: 'screen' });
  const n = await p.evaluate(() => document.querySelectorAll('section.slide').length);
  const pages = [];
  for (let i = 0; i < n; i++) {
    await p.evaluate(([i, title]) => {
      const st = document.getElementById('cv-style') || document.head.appendChild(Object.assign(document.createElement('style'), { id: 'cv-style' }));
      st.textContent = `
        html,body{background:#FAF9F5!important;margin:0;overflow:visible!important}
        .nav,.dots,#count,.count{display:none!important}
        .viewport{overflow:visible!important;height:auto!important}
        .track{transform:none!important;display:block!important;height:auto!important}
        section.slide{display:none!important}
        section.slide.cv-on{display:block!important;position:relative;width:1920px;height:1080px;box-sizing:border-box;
          padding:150px 101px 30px!important;margin:0;background:#FAF9F5!important;overflow:hidden!important}
        section.slide.cv-on .eyebrow,section.slide.cv-on .sub-h,section.slide.cv-on>h2,section.slide.cv-on .foot,
        section.slide.cv-on .fl>h2{display:none!important}
        .cv-title{position:absolute;left:101px;top:24px;font-family:"Noto Sans",sans-serif;font-weight:700;font-size:62px;
          line-height:1.15;color:#1C4587;white-space:nowrap}
        .cv-rule{position:absolute;left:101px;top:125px;width:1715px;height:10px;background:#1A4E91}
        .cv-on .gz-right,.cv-on .gr .cr-box{max-height:none!important;overflow:visible!important}
        .cv-on .cv-body{transform-origin:top left}`;
      document.querySelectorAll('section.slide').forEach((s, k) => s.classList.toggle('cv-on', k === i));
      const s = document.querySelectorAll('section.slide')[i];
      if (!s.querySelector('.cv-title')) {
        const body = document.createElement('div');
        body.className = 'cv-body';
        while (s.firstChild) body.appendChild(s.firstChild);
        s.appendChild(body);
        s.prepend(Object.assign(document.createElement('div'), { className: 'cv-rule' }));
        s.prepend(Object.assign(document.createElement('div'), { className: 'cv-title', textContent: title }));
      }
      // vừa trang: khối nội dung cao quá 1080 − 150 − 30 thì thu nhỏ đều
      const body = s.querySelector('.cv-body');
      body.style.transform = '';
      body.style.width = '';
      // chọn hệ số lớn nhất (≤ 1,4) mà khối nội dung, sau khi dàn lại theo bề ngang 1718 / k, vẫn vừa trang
      const room = 1080 - 150 - 30;
      let k = 1;
      for (const t of [1.4, 1.3, 1.2, 1.1, 1.0]) {
        body.style.width = (1718 / t) + 'px';
        if (body.scrollHeight * t <= room) { k = t; break; }
        k = 0;
      }
      if (!k) { body.style.width = '1718px'; k = room / body.scrollHeight; body.style.width = (1718 / k) + 'px';
                k = Math.min(k, room / body.scrollHeight); }
      body.style.transform = `scale(${k})`;
      // vẽ lại đường nối theo bố cục mới; khối bị thu nhỏ hệ số k thì toạ độ màn hình phải chia k (svg nằm trong khối đó)
      // (k = hệ số vừa chọn ở trên)
      s.querySelectorAll('.vx').forEach(box => {
        const svg = box.querySelector('svg.links'); if (!svg) return;
        const R = box.getBoundingClientRect(); let o = '';
        svg.setAttribute('width', R.width / k); svg.setAttribute('height', R.height / k);
        box.querySelectorAll('[data-to]').forEach(sp => {
          const a = document.getElementById(sp.dataset.to); if (!a) return;
          const ra = a.getBoundingClientRect(), rs = sp.getBoundingClientRect(); if (!rs.width) return;
          const x1 = (ra.left + ra.width / 2 - R.left) / k, y1 = (ra.top + ra.height / 2 - R.top) / k;
          const x2 = (rs.left - R.left - 2) / k, y2 = (rs.top + rs.height / 2 - R.top) / k;
          o += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${sp.dataset.c}" stroke-width="1.3" stroke-opacity=".85"/>`;
        });
        svg.innerHTML = o;
      });
    }, [i, TITLES[i] || 'Kết quả thử nghiệm']);
    await p.waitForTimeout(700);
    const f = path.join(tmp, `page_${String(i + 1).padStart(2, '0')}.pdf`);
    await p.pdf({ path: f, width: '1920px', height: '1080px', printBackground: true, pageRanges: '1',
                  margin: { top: 0, right: 0, bottom: 0, left: 0 } });
    pages.push(f);
  }
  await b.close();
  // trang bìa nguyên bản của mẫu + các trang nội dung
  execFileSync('pdfseparate', ['-f', '1', '-l', '1', template, path.join(tmp, 'cover.pdf')]);
  execFileSync('pdfunite', [path.join(tmp, 'cover.pdf'), ...pages, out]);
  console.log('ok', out, 1 + pages.length, 'trang');
})();
