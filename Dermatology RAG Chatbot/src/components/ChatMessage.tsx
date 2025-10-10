import { Avatar, AvatarFallback } from "./ui/avatar";
import { Bot, User } from "lucide-react";
import { motion } from "motion/react";

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: string[];
  timestamp: Date;
}

interface ChatMessageProps {
  message: Message;
}

export function ChatMessage({ message }: ChatMessageProps) {
  const isAssistant = message.role === "assistant";

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      className={`flex gap-4 px-4 py-6 ${
        isAssistant ? "bg-muted/30" : "bg-background"
      }`}
    >
      <div className="flex-shrink-0">
        <Avatar className={isAssistant ? "bg-primary" : "bg-accent"}>
          <AvatarFallback>
            {isAssistant ? (
              <Bot className="size-5 text-primary-foreground" />
            ) : (
              <User className="size-5 text-foreground" />
            )}
          </AvatarFallback>
        </Avatar>
      </div>

      <div className="flex-1 space-y-2 max-w-3xl">
        <div className="text-foreground whitespace-pre-wrap">
          {message.content}
        </div>

        {message.sources && message.sources.length > 0 && (
          <div className="mt-3 pt-3 border-t border-border">
            <p className="text-muted-foreground mb-1">📚 Nguồn tham khảo:</p>
            <ul className="text-muted-foreground space-y-1">
              {message.sources.map((source, index) => (
                <li key={index}>• {source}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </motion.div>
  );
}
