import { Button } from "./ui/button";
import { motion } from "motion/react";

interface QuickPromptsProps {
  onPromptClick: (prompt: string) => void;
}

const prompts = [
  "Tôi bị mụn viêm 2 tuần nay, có nên nặn không?",
  "Tôi muốn biết nguyên nhân gây nám da",
  "Cách phân biệt dị ứng mỹ phẩm và viêm da tiếp xúc?",
  "Làm thế nào để điều trị vết thâm sau mụn?",
];

export function QuickPrompts({ onPromptClick }: QuickPromptsProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.2 }}
      className="flex flex-col items-center justify-center gap-6 px-4 py-12"
    >
      <div className="text-center space-y-2 max-w-2xl">
        <h1 className="text-primary">DermAssist AI</h1>
        <p className="text-muted-foreground">
          Trợ lý ảo chuyên về da liễu - Tư vấn, chẩn đoán sơ bộ và gợi ý hướng điều trị
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 w-full max-w-3xl">
        {prompts.map((prompt, index) => (
          <motion.div
            key={index}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.3, delay: 0.3 + index * 0.1 }}
          >
            <Button
              variant="outline"
              className="w-full h-auto p-4 text-left justify-start whitespace-normal"
              onClick={() => onPromptClick(prompt)}
            >
              {prompt}
            </Button>
          </motion.div>
        ))}
      </div>

      <p className="text-muted-foreground text-center max-w-xl px-4">
        ⚠️ Lưu ý: DermAssist chỉ cung cấp thông tin tham khảo. Vui lòng tham khảo ý kiến bác sĩ chuyên khoa để có chẩn đoán và điều trị chính xác.
      </p>
    </motion.div>
  );
}
