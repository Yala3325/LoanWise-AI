import html
import smtplib
from email.message import EmailMessage

import httpx

from backend.config import settings


class EmailServiceNotConfiguredError(RuntimeError):
    """Raised when no real email delivery provider is configured."""


class EmailDeliveryError(RuntimeError):
    """Raised when the configured email provider fails to deliver a message."""


def is_resend_configured() -> bool:
    return bool(settings.RESEND_API_KEY and settings.EMAIL_FROM)


def is_smtp_configured() -> bool:
    sender = settings.EMAIL_FROM or settings.SMTP_USERNAME
    return bool(settings.SMTP_HOST and sender)


def is_email_configured() -> bool:
    return is_resend_configured() or is_smtp_configured()


def _build_reset_email_content(recipient_name: str, reset_url: str) -> tuple[str, str, str]:
    safe_name = html.escape(recipient_name or "there")
    safe_url = html.escape(reset_url)
    subject = "Reset your LoanWise AI password"

    text_body = (
        f"Hi {recipient_name or 'there'},\n\n"
        "We received a request to reset your LoanWise AI password.\n"
        f"Reset your password using this link (valid for {settings.RESET_TOKEN_EXPIRE_MINUTES} minutes):\n\n"
        f"{reset_url}\n\n"
        "If you did not request a password reset, you can safely ignore this email.\n\n"
        "— LoanWise AI Security Team"
    )

    html_body = f"""
    <!doctype html>
    <html>
      <body style="margin:0;padding:24px;background:#FFF5EB;font-family:Inter,Arial,sans-serif;color:#333333;">
        <div style="max-width:520px;margin:0 auto;background:#FFFFFF;border:1px solid #F3E4D5;border-radius:14px;padding:32px;">
          <div style="display:inline-block;background:#FCE8D5;color:#333333;font-weight:700;font-size:13px;padding:6px 12px;border-radius:8px;margin-bottom:18px;">
            LoanWise AI
          </div>
          <h2 style="margin:0 0 12px;font-size:20px;color:#333333;">Reset your password</h2>
          <p style="margin:0 0 16px;font-size:14px;line-height:1.6;color:#555555;">
            Hi {safe_name}, we received a request to reset the password for your LoanWise AI account.
          </p>
          <p style="margin:24px 0;">
            <a href="{safe_url}" style="display:inline-block;background:#F4A261;color:#FFFFFF;text-decoration:none;font-weight:600;font-size:14px;padding:12px 22px;border-radius:10px;">
              Reset Password
            </a>
          </p>
          <p style="margin:0 0 12px;font-size:12px;line-height:1.6;color:#777777;">
            This link expires in {settings.RESET_TOKEN_EXPIRE_MINUTES} minutes and can only be used once.
          </p>
          <p style="margin:0;font-size:12px;line-height:1.6;color:#777777;">
            If you did not request this change, you can safely ignore this email.
          </p>
        </div>
      </body>
    </html>
    """.strip()

    return subject, text_body, html_body


def send_password_reset_email(
    recipient_email: str,
    recipient_name: str,
    reset_url: str,
) -> None:
    """Send password reset link through configured Resend or SMTP provider."""
    if not is_email_configured():
        raise EmailServiceNotConfiguredError(
            "Password reset email delivery is not configured on this server."
        )

    subject, text_body, html_body = _build_reset_email_content(
        recipient_name=recipient_name,
        reset_url=reset_url,
    )

    if is_resend_configured():
        from_header = (
            f"{settings.EMAIL_FROM_NAME} <{settings.EMAIL_FROM}>"
            if settings.EMAIL_FROM_NAME
            else settings.EMAIL_FROM
        )
        try:
            response = httpx.post(
                "https://api.resend.com/emails",
                headers={
                    "Authorization": f"Bearer {settings.RESEND_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "from": from_header,
                    "to": [recipient_email],
                    "subject": subject,
                    "text": text_body,
                    "html": html_body,
                },
                timeout=15.0,
            )
            if response.status_code >= 400:
                raise EmailDeliveryError(
                    f"Resend API rejected email ({response.status_code})."
                )
        except httpx.HTTPError as exc:
            raise EmailDeliveryError(f"Email delivery request failed: {exc}") from exc
        return

    # SMTP provider
    sender_email = settings.EMAIL_FROM or settings.SMTP_USERNAME
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = (
        f"{settings.EMAIL_FROM_NAME} <{sender_email}>"
        if settings.EMAIL_FROM_NAME
        else sender_email
    )
    msg["To"] = recipient_email
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    try:
        if settings.SMTP_USE_SSL:
            with smtplib.SMTP_SSL(
                settings.SMTP_HOST,
                settings.SMTP_PORT,
                timeout=15,
            ) as smtp:
                if settings.SMTP_USERNAME and settings.SMTP_PASSWORD:
                    smtp.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD)
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(
                settings.SMTP_HOST,
                settings.SMTP_PORT,
                timeout=15,
            ) as smtp:
                if settings.SMTP_USE_TLS:
                    smtp.starttls()
                if settings.SMTP_USERNAME and settings.SMTP_PASSWORD:
                    smtp.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD)
                smtp.send_message(msg)
    except Exception as exc:
        raise EmailDeliveryError(f"SMTP delivery failed: {exc}") from exc
