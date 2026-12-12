"""Build the eight-page report with ReportLab 4.4.4 and DejaVu fonts.

Run scripts/ve_hinh_bao_cao.py in the training environment first. A current
tmp/pdfs/pytest.xml and the three official submission evaluations are required.
"""
import csv,json,xml.etree.ElementTree as ET
from pathlib import Path
from html import escape
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.utils import ImageReader

ROOT=Path('.')
pdfmetrics.registerFont(TTFont('DV','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('DV-B','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
pdfmetrics.registerFontFamily('DV',normal='DV',bold='DV-B',italic='DV',boldItalic='DV-B')
TEAL=colors.HexColor('#136b7b');INK=colors.HexColor('#18252d');LIGHT=colors.HexColor('#eaf1f3')
styles={
 'body':ParagraphStyle('body',fontName='DV',fontSize=9.5,leading=14,spaceAfter=8,textColor=INK),
 'small':ParagraphStyle('small',fontName='DV',fontSize=8,leading=11,spaceAfter=6,textColor=INK),
 'h':ParagraphStyle('h',fontName='DV-B',fontSize=17,leading=22,spaceAfter=14,textColor=TEAL),
 'sub':ParagraphStyle('sub',fontName='DV-B',fontSize=11,leading=15,spaceAfter=8,textColor=INK),
 'cell':ParagraphStyle('cell',fontName='DV',fontSize=8.3,leading=11),
}
story=[]
def p(text,style='body'):story.append(Paragraph(text,styles[style]))
def h(text):p(text,'h')
def sub(text):p(text,'sub')
def table(rows,widths):
 data=[[Paragraph(escape(str(c)),styles['cell']) for c in row] for row in rows]
 t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('LINEBELOW',(0,0),(-1,0),.8,TEAL),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d9e1e5')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.append(t);story.append(Spacer(1,10))
def image(path,maxheight):
 w,hh=ImageReader(path).getSize();width=505;height=width*hh/w
 if height>maxheight:width*=maxheight/height;height=maxheight
 story.append(Image(path,width=width,height=height));story.append(Spacer(1,6))
def page():story.append(PageBreak())
def source(text):p('Nguồn dữ liệu: '+escape(text),'small')
def result(lv):return json.load(open(f'nop-bai/danh-gia/ket-qua-{lv}.json'))
results={lv:result(lv) for lv in ['1-1','1-4','2-4']}
root=ET.parse('tmp/pdfs/pytest.xml').getroot();suites=list(root.iter('testsuite'))
nt=sum(int(s.get('tests',0)) for s in suites);fail=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
classes={}
for c in root.iter('testcase'):
 name=c.get('classname','').split('.')[-1];classes[name]=classes.get(name,0)+1

h('PPO cho Super Mario Bros')
p('BÁO CÁO ĐỒ ÁN · Nhóm Linh, Hiền, Cúc, Chi · Cập nhật 12/12/2026','small')
sub('1. Cài đặt và kiểm tra')
p('Nhóm tự cài các khối PPO để điều khiển Mario từ điểm ảnh trong mo-supermario-v0. Tác tử học trên màn 1-1, chuyển giao sang màn thưởng 1-4, rồi dùng trọng số 1-4 cho màn ngoài danh sách 2-4. Ba checkpoint được chọn đều đạt 20/20 theo giao thức chấm của đề trong lần kiểm tra cuối.')
p('Mỗi quyết định lặp tối đa 4 khung hình. FrameSkip cộng phần thưởng và lấy max hai khung cuối để giảm sprite nhấp nháy. GrayResize chuyển RGB sang ảnh xám 84 × 84; bốn ảnh liên tiếp tạo quan sát (4,84,84). ScalarizeReward lấy tích vô hướng với trọng số (1; 1; 2; 0,05; 0,05), lần lượt cho tiến độ, thời gian, chết, xu và địch.')
p('ActorCritic chuẩn hóa ảnh về [0,1], dùng ba lớp CNN (32 kênh, kernel 8/stride 4; 64 kênh, 4/2; 64 kênh, 3/1), rồi lớp 512 nút. Hai đầu ra sinh logits của bảy hành động simple và giá trị trạng thái. Hành động được lấy mẫu từ phân phối Categorical.')
p('GAE dùng giá trị quan sát cuối để bootstrap khi truncated; terminated đặt giá trị tương lai bằng 0. Truy hồi lợi thế cắt ở cả hai ranh giới để tránh nối hai lượt. PPO tối thiểu hóa policy loss cắt tỷ số, cộng 0,25 × value MSE và trừ 0,01 × entropy. Lợi thế được chuẩn hóa theo minibatch, gradient được cắt norm ở 0,5.')
sub(f'Kiểm tra mã nguồn · {nt-fail}/{nt} bài qua')
table([['Nhóm kiểm tra','Số bài'],*[[k.replace('test_',''),str(v)] for k,v in sorted(classes.items())]],[350,155])
p('Các lỗi và rủi ro đã xử lý gồm phân biệt kết thúc thật với cắt lượt, bootstrap đúng final_obs khi autoreset, và đặt lại optimizer/global_step trước khi chuyển sang màn mới. Việc gia hạn một lịch train đã anneal được ghi riêng trong lịch sử 2-4.')
source('mario_ppo/{wrappers,model,ppo,train,env}.py; tmp/pdfs/pytest.xml (bản kiểm tra cùng ngày được sao vào nop-bai/validation).')
page()

h('2. Thiết lập huấn luyện')
table([['Tham số chung','Giá trị'],['Thiết bị; môi trường; Torch threads','CPU; 16; 2'],['Rollout; minibatch; epoch','256 bước/môi trường; 8; 4'],['γ; GAE λ; PPO clip','0,99; 0,95; 0,2'],['Adam lr; eps; lịch lr','0,00025; 0,00001; giảm tuyến tính'],['Entropy; value; gradient norm','0,01; 0,25; 0,5'],['NOOP khi train; chuẩn hóa reward','Ngẫu nhiên 0–30; bật'],['Checkpoint; eval giữa train','Mỗi 500.000 bước; 5 lượt']],[220,285])
table([['Model chọn','Nguồn và seed train','Bước thực tế'],['1-1 / Cúc','Khởi tạo ngẫu nhiên; seed 1','3.002.368'],['1-4 / Chi','Trọng số 1-1; optimizer mới; seed 2; shaping','3.002.368'],['2-4 / Hiền','Trọng số 1-4; optimizer mới; seed 1; resume 1M → 3M','3.002.368']],[100,290,115])
p('Với 16 × 256 = 4.096 mẫu mỗi cập nhật, số bước kết thúc được làm tròn lên mốc rollout. Mạng chỉ nhận ảnh. Các khóa shaping của 1-4 chỉ có hiệu lực khi train; cấu hình 2-4 dùng reward gốc đã vô hướng hóa.')
sub('Phần cứng, tốc độ và thời gian')
table([['Lượt train','SPS cuối log','Thời gian ước tính'],['1-1 Cúc 3M','140,8','5,92 giờ'],['1-4 Chi 3M','139,5','5,98 giờ'],['2-4 Hiền, ba đoạn','138,9 / 141,9 / 137,4','6,16 giờ, gồm phần phải chạy lại']],[205,140,160])
p('Thời gian trên được ước tính từ số bước từng đoạn chia SPS tích lũy cuối đoạn, bao gồm ảnh hưởng checkpoint/eval trước mốc đo. Repo thiếu thời gian tường chính xác cho toàn bộ các phiên. Máy kiểm tra hiện tại là Ubuntu WSL trên AMD Ryzen AI 7 350, 8 nhân/16 luồng; model CPU của các phiên Kaggle và máy train khác chưa được ghi đầy đủ trong artefact.')
source('config.yaml/progress.csv của từng run; nop-bai/model_manifest.json; cấu hình mặc định và lịch sử resume 2-4.')
page()

h('3. Đường cong học màn 1-1')
image('figures/so-sanh-gamma-1-1.png',505)
p('<b>Hình 1.</b> Bốn lượt train 3M, γ = 0,9 và 0,99, mỗi γ có seed train 1 và 2. Sáu chỉ số train và đánh giá 5 lượt được vẽ theo số bước. Các mốc bước lặp do resume của Cúc đã được gộp, giữ bản ghi cuối.','small')
p('Ở đầu quá trình, γ = 0,9 tăng x và tỷ lệ chạm cờ sớm hơn. Đến khoảng 2,5–3M, cả bốn lượt gần trần. Entropy giảm từ khoảng 1,94 xuống 0,62–0,76, thể hiện chính sách dần tập trung hành động. KL và clipfrac giảm gần 0 khi lr anneal gần 0; chúng cần được diễn giải cùng kết quả chấm độc lập.')
p('Trung bình 50 cập nhật cuối, lợi tức của Hiền/Linh/Cúc/Chi lần lượt khoảng 101,68; 101,74; 102,22; 102,15. Các tỷ lệ thắng từ cửa sổ train chỉ hỗ trợ chẩn đoán vì môi trường train còn NOOP và chuẩn hóa reward.')
source('docs/thi-nghiem-gamma.md; runs/1-1/{hien,linh,cuc,chi}/; scripts/ve_do_thi.py.')
page()

h('4. Thí nghiệm so sánh')
sub('4.1. Thay γ trên 1-1')
p('Giả thuyết trước khi chạy là γ = 0,99 giúp khai thác phần thưởng xa hơn. Bốn lượt dùng cùng mã, cấu hình và ngân sách 3M, chỉ đổi γ và seed train. Bản chạy thử 8 môi trường của Linh được loại khỏi phép so sánh để giữ kích thước rollout bằng nhau.')
table([['Người','γ','Seed train','Thắng / 20','X trung bình'],['Hiền','0,9','1','19','3.126,3'],['Linh','0,9','2','19','3.126,5'],['Cúc','0,99','1','20','3.161,0'],['Chi','0,99','2','20','3.161,0']],[90,65,95,110,145])
p('γ = 0,99 hơn một lượt trên mỗi seed ở phép chấm 20 lượt chung seed 2026. Chênh lệch nhỏ và phụ thuộc mẫu đánh giá nên chỉ hỗ trợ việc ưu tiên checkpoint đã đo. Chưa đủ dữ liệu để khẳng định γ = 0,99 tốt hơn trên mọi seed. Bản 1-1 của Cúc được chọn làm nguồn vì đạt 100/100 ở kiểm tra bổ sung.')
sub('4.2. Chuyển giao và từ đầu trên 1-4')
p('Mỗi cặp có cùng γ = 0,99, seed train 1 và lịch total_steps đặt trước. Chỉ đổi resume từ trọng số 1-1 bước 0 sang khởi tạo ngẫu nhiên. Cặp 2M chạy trên cùng máy. Các lượt đều dùng reward cơ sở. Model shaping của Chi được đánh giá như một ứng viên riêng.')
table([['Ngân sách','Chuyển giao / 100','Từ đầu / 100','Kết quả 20 lượt cuối'],['1M','94','91','17/20 và 19/20'],['2M','97','98','20/20 và 20/20']],[105,130,130,140])
p('Chênh lệch kết quả cuối nhỏ và đổi chiều giữa 1M và 2M. Mỗi ô có một seed train nên chưa có kết luận chắc về xác suất thắng. Tăng ngân sách đi cùng cải thiện ở cả hai cách khởi tạo; nguyên nhân cần được kiểm chứng bằng thêm seed cân bằng.')
source('results/so-sanh-1-1-20261126/summary.json; results/so-sanh-chuyen-giao-tu-dau-1-4/; docs/bao-cao-phan-cuc.md.')
page()

h('5. Chuyển giao và lịch học')
image('figures/bao-cao/chuyen-giao-2m.png',305)
p('<b>Hình 2.</b> Cặp 1-4 ở ngân sách 2M, seed train 1. Đường được làm mượt trung bình trượt 10 cập nhật. Chuyển giao khởi động với entropy thấp và KL cao hơn vì chính sách 1-1 phải thích nghi sang màn mới.','small')
table([['Mốc train, cặp 2M','Chuyển giao','Từ đầu'],['X trung bình ≥ 2.000','164k','213k'],['Flag train ≥ 0,5','213k','262k'],['Flag train ≥ 0,8','410k','438k'],['Flag train ≥ 0,95','664k','922k']],[255,125,125])
p('Chuyển giao đạt tiến độ sớm hơn, nhưng các đường tỷ lệ thắng tiến gần nhau sau khoảng 0,5M. Kỹ năng chạy và nhảy học từ 1-1 giúp giai đoạn đầu; các chướng ngại lâu đài vẫn cần học lại. Mốc train ≥ 0,95 nhạy với nhiễu của cửa sổ 100 lượt, nên kết luận cuối dựa thêm trên chấm độc lập 100 lượt.')
sub('Model 1-4 được chọn')
p('Chi và Linh cùng đạt 100/100 ở seed đánh giá 2026. Nhóm chọn Chi vì cùng số lượt thắng với 3.002.368 bước so với 9.506.816 của Linh. Bản Hiền 5M và Cúc từ đầu 2M cùng đạt 98/100. Ngân sách, seed và shaping khác nhau giữa các ứng viên nên bảng chọn model phản ánh kết quả checkpoint, chưa tách riêng tác động của từng lựa chọn.')
source('figures/bao-cao/chuyen-giao-2m.png; results/so-sanh-1-4-bon-nguoi-100-luot-20261204/; scripts/moc_toc_do_hoc.py.')
page()

h('6. Phân tích thất bại')
image('figures/bao-cao/vi-tri-ket-thuc.png',300)
p('<b>Hình 3.</b> Phân bố x cuối lượt trên cùng giao thức 100 lượt, seed 2026. Trên 1-4, baseline và model Chi có ngân sách 1M/3M và seed train khác nhau. Biểu đồ 4-2 làm rõ cụm kết thúc trong warp zone.','small')
p('<b>1-4.</b> Baseline thua ở vùng lửa giữa màn và sát rìu Bowser; 5/6 lượt thua trong 100 lượt nằm gần x = 2.226–2.233. Chi dùng +10 khi chạm cờ/rìu, +0,01 cho mỗi đơn vị vượt kỷ lục x, phạt đứng yên sau 30 bước và cắt lượt sau 150 bước không tiến. Model Chi đạt 100/100; kết quả hỗ trợ lựa chọn checkpoint này. Việc đổi đồng thời ngân sách, seed và shaping giới hạn suy luận về nguyên nhân cải thiện.')
p('<b>4-2.</b> Checkpoint còn lưu của Chi ở 1.003.520 bước đạt 0/20 và 6/100. Trong 100 lượt, 56 lượt đến warp zone khoảng x = 3.518–3.569 rồi hết giờ. Cột cờ ở khoảng x = 3.161. Tiến độ x vẫn tăng trong khi flag train giảm là dấu hiệu thưởng theo x có thể khuyến khích nhánh lệch đích. Đánh giá 0/20 vẫn có thể đi cùng 6/100 vì kích thước mẫu khác nhau.')
p('Hướng sửa được đề xuất là giảm hoặc bỏ progress_bonus trên 4-2, rồi chạy đối chứng cùng nguồn, seed và ngân sách. Nhóm ưu tiên checkpoint 2-4 đã vượt màn và dành thời gian hoàn thiện sản phẩm nộp.')
source('runs/4-2/chi/evaluation_100.json; docs/chi-ban-giao-hien-linh.md; baseline 1-4 và kết quả Chi. Quan sát warp zone theo video và phân tích của Chi.')
page()

h('7. Màn ngoài danh sách và kết quả cuối')
image('figures/bao-cao/2-4-duong-cong.png',405)
p('<b>Hình 4.</b> Lịch sử 2-4 đã gộp đúng các đoạn, làm mượt 10 cập nhật. Vạch đứt ở 1,00352M là lúc đổi đích lịch lr từ 1M sang 3M; vạch chấm ở 1,503232M là checkpoint khôi phục. Phần vượt checkpoint trước khi ngắt đã bị loại khỏi đường gộp.','small')
p('2-4 dùng chuỗi chuyển giao 1-1 của Cúc → 1-4 của Chi → 2-4 của Hiền. Tác tử 2-4 dùng reward cơ sở. Sau 1M, lr được tính lại theo ngân sách 3M và optimizer được resume. Lượt chạy bị ngắt ở 1.576.960; khôi phục từ 1.503.232 khiến 73.728 bước phải chạy lại. Đây là một lịch train nhiều đoạn, cần ghi cả cấu hình từng đoạn khi tái tạo.')
table([['2-4','20 lượt, seed 2026','100 lượt, seed 2026'],['1M','18/20','88/100'],['3M','20/20','98/100']],[135,185,185])
p('Bản 3M tăng 10 điểm phần trăm ở mẫu 100 lượt. Mỗi ngân sách chỉ có một seed train nên kết luận giới hạn trong các checkpoint đã đo. 2-4 nằm ngoài danh sách bắt buộc; đề nêu 4-2, 7-1, 8-1 làm ví dụ cho phần này.')
page()

h('8. Tái tạo và phân công')
table([['Model nộp','Bước','20 lượt cuối','100 lượt bổ sung'],*[[lv,f"{results[lv]['global_step']:,}".replace(',','.'),f"{round(results[lv]['flag_rate']*20)}/20",{'1-1':'100/100','1-4':'100/100','2-4':'98/100'}[lv]] for lv in results]],[105,130,135,135])
p('Chấm độc lập dùng seed 2026, tối đa 3.000 bước mỗi lượt. Lượt i bắt đầu sau 0–30 bước NOOP được sinh từ seed chung; chính sách lấy mẫu hành động. Môi trường đánh giá tắt shaping và chuẩn hóa reward. Với cả ba màn, bản chấm 20 lượt cuối đạt ngưỡng 16/20 theo đề. Các số 100 lượt được giữ làm kiểm tra bổ sung.')
sub('Lệnh kiểm tra model nộp')
p('python -m mario_ppo.evaluate --ckpt checkpoints/2-4.pt --level 2-4 --episodes 20 --seed 2026 --out ket-qua-2-4.json --video 2-4.mp4','small')
p('Đổi 2-4 thành 1-1 hoặc 1-4 để chấm hai model còn lại. Trong repo, các tệp nằm dưới nop-bai/. model_manifest.json ghi nguồn và SHA-256 từng checkpoint. Nhật ký 2-4 có resume_history.json và cấu hình ba đoạn, bộ đếm bước đã gộp theo checkpoint thực sự dùng.')
table([['Thành viên','Đóng góp mã và phân tích','Lượt train chính'],['Hiền','Wrappers; hạ tầng; chấm model; ghép báo cáo và đóng gói','1-1 γ=0,9 seed 1; 1-2/1-4; 4-2/7-1/8-1/2-4'],['Linh','ActorCritic; so sánh γ; đồ thị và nội dung slide','1-1 γ=0,9 seed 2; 2-1/3-1; 1-4 và 7-1 seed 2'],['Cúc','GAE; value loss; KL/clipfrac; chuyển giao so với từ đầu','1-1 γ=0,99 seed 1; 3-3/4-1; đối chứng 1-4 ở 1M/2M'],['Chi','Policy loss; PPO update; shaping; phân tích thất bại','1-1 γ=0,99 seed 2; 5-2/6-1; 1-4 shaping; 4-2 shaping']],[65,240,200])
p('Các lượt chạy hỗ trợ đã được tổng hợp theo từng buổi. Hiền phụ trách demo 1-1 và thiết lập; Linh phụ trách PPO, chẩn đoán và ghép slide; Cúc trình bày chuyển giao/màn thưởng; Chi trình bày thất bại và shaping. Kết quả của model là đánh giá trên các mẫu khởi đầu cố định, cần thêm seed train cân bằng để suy rộng về phương pháp.')
source('de-bai.md; ke-hoach-mario-ppo.md; docs/{thi-nghiem-gamma,bao-cao-phan-cuc,chi-ban-giao-hien-linh}.md; JSON gốc nằm trong results/ và runs/.')

def decorate(c,doc):
 c.setFillColor(TEAL);c.rect(43,793,505,2,fill=1,stroke=0)
 c.setFont('DV',8);c.setFillColor(INK);c.drawString(43,808,'MARIO PPO  /  BÁO CÁO ĐỒ ÁN')
 c.setFont('DV',7.5);c.drawString(43,27,'Linh · Hiền · Cúc · Chi');c.drawRightString(548,27,f'{doc.page} / 8')
Path('nop-bai').mkdir(exist_ok=True)
doc=SimpleDocTemplate('nop-bai/bao-cao.pdf',pagesize=(595.28,841.89),rightMargin=45,leftMargin=45,topMargin=59,bottomMargin=43,title='PPO cho Super Mario Bros',author='Linh, Hiền, Cúc, Chi')
doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
print('Created nop-bai/bao-cao.pdf')
