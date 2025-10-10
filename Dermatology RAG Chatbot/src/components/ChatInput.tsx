import { useState, KeyboardEvent } from "react";
import { Button } from "./ui/button";
import { Textarea } from "./ui/textarea";
import { Send, ImagePlus } from "lucide-react";

interface ChatInputProps {
  onSendMessage: (message: string) => void;
  disabled?: boolean;
}

export function ChatInput({ onSendMessage, disabled }: ChatInputProps) {
  const [input, setInput] = useState("");

  const handleSend = () => {
    if (input.trim() && !disabled) {
      onSendMessage(input.trim());
      setInput("");
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="border-t border-border bg-background px-4 py-4">
      <div className="max-w-4xl mx-auto flex gap-2 items-end">
        <Button
          variant="outline"
          size="icon"
          className="flex-shrink-0 h-12 w-12"
          disabled={disabled}
          title="Tải lên hình ảnh (Tính năng sắp ra mắt)"
        >
          <ImagePlus className="size-5" />
        </Button>

        <div className="flex-1 relative">
          <Textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Nhập câu hỏi về da liễu..."
            disabled={disabled}
            className="resize-none min-h-[3rem] max-h-[200px] pr-12"
            rows={1}
          />
        </div>

        <Button
          onClick={handleSend}
          disabled={!input.trim() || disabled}
          size="icon"
          className="flex-shrink-0 h-12 w-12"
        >
          <Send className="size-5" />
        </Button>
      </div>
    </div>
  );
}
