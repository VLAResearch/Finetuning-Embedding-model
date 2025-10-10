// Mock RAG responses for dermatology questions
export const mockRAGResponses: Record<string, { response: string; sources: string[] }> = {
  "mụn": {
    response: `Mụn trứng cá (Acne vulgaris) là tình trạng da phổ biến, đặc biệt ở tuổi thanh thiên niên. Có một số điều quan trọng bạn cần biết:

🚫 **KHÔNG NÊN nặn mụn** vì:
• Làm tăng nguy cơ nhiễm trùng và viêm sâu hơn
• Gây sẹo lõm, thâm đen khó điều trị
• Vi khuẩn có thể lan sang các vùng da khác

✅ **Nên làm gì:**
• Rửa mặt nhẹ nhàng 2 lần/ngày bằng sữa rửa mặt dịu nhẹ
• Sử dụng kem trị mụn có Benzoyl Peroxide (2.5-5%) hoặc Salicylic Acid
• Không chạm tay vào mặt thường xuyên
• Thay gối thường xuyên

👨‍⚕️ **Khi nào cần gặp bác sĩ:**
• Mụn viêm kéo dài > 2 tuần không thuyên giảm
• Mụn sưng to, đau nhiều (mụn bọc)
• Xuất hiện nhiều mụn cùng lúc

Nếu tình trạng không cải thiện sau 5-7 ngày tự chăm sóc, hãy đến gặp bác sĩ da liễu để được điều trị phù hợp.`,
    sources: [
      "American Academy of Dermatology - Acne Treatment Guidelines (2024)",
      "NIH MedlinePlus - Acne Management",
      "WHO - Skin Health Resources"
    ]
  },
  
  "nám": {
    response: `Nám da (Melasma) là tình trạng tăng sắc tố da gây ra các đốm sạm màu, thường xuất hiện trên mặt.

🔍 **Nguyên nhân chính:**
• Phơi nắng không bảo vệ (nguyên nhân hàng đầu)
• Thay đổi nội tiết tố (mang thai, thuốc tránh thai)
• Yếu tố di truyền
• Stress và rối loạn hormon
• Sử dụng mỹ phẩm không phù hợp

🛡️ **Phòng ngừa và điều trị:**
• Sử dụng kem chống nắng SPF 50+ MỖI NGÀY (quan trọng nhất!)
• Đội mũ, đeo kính râm khi ra ngoài
• Tránh phơi nắng trực tiếp giữa 10h-16h
• Sử dụng serum/kem có vitamin C, niacinamide
• Các phương pháp điều trị chuyên sâu: laser, peel da (cần bác sĩ)

⏱️ **Lưu ý:**
Điều trị nám cần kiên trì, thường mất 3-6 tháng mới thấy kết quả rõ rệt. Chống nắng là chìa khóa quan trọng nhất!`,
    sources: [
      "American Academy of Dermatology - Melasma Treatment",
      "Journal of Clinical and Aesthetic Dermatology (2023)",
      "NIH - Hyperpigmentation Disorders"
    ]
  },

  "dị ứng": {
    response: `**Phân biệt dị ứng mỹ phẩm và viêm da tiếp xúc:**

🔴 **Dị ứng tiếp xúc (Allergic Contact Dermatitis):**
• Phản ứng của hệ miễn dịch với chất gây dị ứng
• Triệu chứng: đỏ, ngứa, phồng rộp, bong tróc
• Xuất hiện sau 24-48 giờ tiếp xúc
• Có thể lan rộng ra ngoài vùng tiếp xúc

🟡 **Viêm da kích ứng (Irritant Contact Dermatitis):**
• Do hóa chất làm tổn thương trực tiếp da
• Triệu chứng: rát, nóng, đỏ, khô căng
• Xuất hiện ngay hoặc sau vài giờ
• Chỉ ở đúng vùng tiếp xúc

✅ **Cách xử lý:**
1. Ngừng ngay sản phẩm nghi ngờ
2. Rửa sạch vùng da bằng nước mát
3. Chườm lạnh để giảm ngứa, sưng
4. Dùng kem dưỡng ẩm không mùi
5. Tránh gãi, chà xát

⚠️ **Khi nào cần gặp bác sĩ:**
• Triệu chứng nặng: sưng mặt, khó thở
• Tình trạng không giảm sau 3-5 ngày
• Có dấu hiệu nhiễm trùng (mủ, sốt)`,
    sources: [
      "American Contact Dermatitis Society Guidelines",
      "European Academy of Dermatology - Contact Dermatitis",
      "NIH - Allergic and Irritant Contact Dermatitis"
    ]
  },

  "thâm": {
    response: `**Điều trị vết thâm sau mụn (Post-Inflammatory Hyperpigmentation - PIH):**

Vết thâm sau mụn là tình trạng tăng sắc tố do viêm, rất phổ biến ở da người Việt Nam.

💊 **Các phương pháp điều trị:**

**1. Chăm sóc tại nhà:**
• Kem có AHA/BHA: tẩy tế bào chết, làm đều màu da
• Vitamin C serum: chống oxy hóa, làm sáng da
• Niacinamide 5-10%: giảm tăng sắc tố
• Retinol/Tretinoin: tăng tốc tái tạo da
• **QUAN TRỌNG:** Chống nắng SPF 50+ hàng ngày!

**2. Điều trị chuyên sâu (tại phòng khám):**
• Chemical peel (lột da hóa học)
• Laser Q-switched, Fractional CO2
• Microneedling kết hợp serum
• LED light therapy

⏳ **Thời gian điều trị:**
• Thâm nhẹ: 2-3 tháng
• Thâm sâu: 6-12 tháng

🎯 **Tips quan trọng:**
• Kiên trì và kiên nhẫn
• Không nặn mụn để tránh thâm mới
• Sử dụng kem chống nắng MỖI NGÀY
• Tránh các sản phẩm gây kích ứng`,
    sources: [
      "Journal of the American Academy of Dermatology - PIH Treatment",
      "Dermatology Practical & Conceptual (2024)",
      "Asian Journal of Dermatology - Hyperpigmentation in Asian Skin"
    ]
  }
};

export function getMockResponse(userMessage: string): { response: string; sources: string[] } {
  const messageLower = userMessage.toLowerCase();
  
  // Check for keywords and return appropriate response
  if (messageLower.includes("mụn") || messageLower.includes("acne") || messageLower.includes("nặn")) {
    return mockRAGResponses["mụn"];
  }
  
  if (messageLower.includes("nám") || messageLower.includes("melasma") || messageLower.includes("sạm")) {
    return mockRAGResponses["nám"];
  }
  
  if (messageLower.includes("dị ứng") || messageLower.includes("viêm da") || messageLower.includes("mỹ phẩm")) {
    return mockRAGResponses["dị ứng"];
  }
  
  if (messageLower.includes("thâm") || messageLower.includes("sẹo") || messageLower.includes("vết")) {
    return mockRAGResponses["thâm"];
  }
  
  // Default response
  return {
    response: `Cảm ơn bạn đã đặt câu hỏi. Tôi là DermAssist AI - trợ lý ảo chuyên về da liễu.

Hiện tại tôi có thể tư vấn về các vấn đề sau:
• Mụn trứng cá và cách điều trị
• Nám da và tăng sắc tố
• Dị ứng và viêm da tiếp xúc
• Vết thâm sau mụn
• Chăm sóc da cơ bản

Bạn có thể hỏi chi tiết hơn về vấn đề da liễu bạn đang gặp phải, tôi sẽ cố gắng hỗ trợ tốt nhất!

⚠️ **Lưu ý quan trọng:** Thông tin tôi cung cấp chỉ mang tính chất tham khảo. Đối với các vấn đề da liễu nghiêm trọng hoặc kéo dài, vui lòng đến gặp bác sĩ da liễu để được khám và điều trị chính xác.`,
    sources: [
      "American Academy of Dermatology - General Dermatology Resources",
      "NIH MedlinePlus - Skin Conditions and Treatments"
    ]
  };
}
