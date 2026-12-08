# Google Antigravity-তে শুরু করো

১. ZIP খুলে ভেতরের NidusLab ফোল্ডারটি Antigravity-তে খোলো। এই ফোল্ডারেই README.md ও src থাকবে।

২. প্রথমে ব্রাউজারে output/review.html খোলো। ইন্টারনেট বা API key লাগবে না। Ctrl+F দিয়ে Table A.1.1 খুঁজে দেখো। “Scales to big data” কলামে দুটো slow আছে। তারপর Figure 7.1.1 খুঁজে দেখো। Income above 40k এবং Debt ratio above 0.45 দুটোই yes হলে Reject হবে। ঠিক 0.45 হলে দ্বিতীয় উত্তর no হবে।

৩. Antigravity-র চ্যাটে নিচের ইংরেজি নির্দেশনাটি দাও।

> Read ANTIGRAVITY.md and README.md. Run the Stage 1 verification, then implement and test Stage 2 in this folder. Explain your changes and the test results in Bangla. Keep the original PDFs and existing extraction tests intact.

৪. প্রথম ধাপটি নিজে চালাতে চাইলে Windows-এ Python 3.12 ইনস্টল থাকা অবস্থায় প্রজেক্ট ফোল্ডারের PowerShell-এ এক লাইন করে চালাও।

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.extract
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

কমান্ডের শেষে ১৪টি টেস্টের ফল OK দেখলে প্রথম ধাপের যাচাই শেষ। এখানে ভার্চুয়াল এনভায়রনমেন্ট আলাদা করে activate করতে হবে না। py কাজ না করলে python --version দিয়ে সংস্করণ দেখো। Python 3.12 হলে প্রথম লাইনে py -3.12 এর জায়গায় python লেখো।

## ইন্টারভিউর আগে নিজে দেখে বোঝো

- ৩৩ নম্বর PDF পৃষ্ঠার নিচে ছাপা আছে ২৯। API-তে page হবে 33। প্রথম চার পৃষ্ঠা বাদ দিয়ে গণনা শুরু করলে ভুল হবে।
- ১৬ নম্বর পাতার গ্রাফে একটি ফিচার আছে। বাড়ির উদাহরণে আছে area এবং age। ৭০ বর্গমিটার ও ৫ বছরের জন্য (40 + 2.1 × 70 − 1.5 × 5) × 1000 = 179500 ডলার।
- বইয়ের উপযোগী করে মাপা সারি-কলাম, সমীকরণের গাণিতিক রূপ আর ফিগারের বর্ণনা src/layout.py-তে রাখা হয়েছে। এগুলো কীভাবে তৈরি হয়েছে সে বিষয়ে AI_USAGE.md পড়ো।
- Antigravity-র পরের কাজ শেষ হলে output/records.json ও পরের ধাপের chunks তুলনা করো। টেবিল, ফিগার ও worked example যেন মাঝখানে ভাগ না হয়।
