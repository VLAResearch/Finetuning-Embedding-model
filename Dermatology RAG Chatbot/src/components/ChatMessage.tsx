import { Avatar, AvatarFallback } from "./ui/avatar";
import { User, HeartPulse } from "lucide-react";
import { motion } from "framer-motion";

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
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
      style={{ width: "100%" }}
      className={`flex gap-4 px-4 py-6 ${isAssistant ? "justify-start" : "justify-end"}`}
    >
      {isAssistant ? (
        <>
          <div style={{ flexShrink: 0 }}>
            <Avatar className="bg-primary">
              <AvatarFallback>
                <HeartPulse className="size-5 text-primary-foreground" fill="currentColor" />
              </AvatarFallback>
            </Avatar>
          </div>
          <div className="flex-1" style={{ textAlign: "left" }}>
            <div style={{ display: "inline-block", backgroundColor: "#FEF3C7", color: "#92400E", padding: "12px", borderRadius: "8px" }} className="whitespace-pre-wrap">
              {message.content}
            </div>
          </div>
        </>
      ) : (
        <>
          <div className="flex-1" style={{ textAlign: "right" }}>
            <div style={{ display: "inline-block", backgroundColor: "#DBEAFE", color: "#1E40AF", padding: "12px", borderRadius: "8px" }} className="whitespace-pre-wrap">
              {message.content}
            </div>
          </div>
          <div style={{ flexShrink: 0 }}>
            <Avatar className="bg-accent">
              <AvatarFallback>
                <User className="size-5 text-foreground" fill="currentColor" />
              </AvatarFallback>
            </Avatar>
          </div>
        </>
      )}
    </motion.div>
  );
}
