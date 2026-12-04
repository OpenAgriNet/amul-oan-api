-- The farmer's mobile from Amul Pashudhan (GetFarmerMobileByTagNo with the alert's
-- Pashu Aadhaar). The call and the WhatsApp go only to this number, never to the
-- partner's farmer_contact.

ALTER TABLE heat_alert_webhook_events
    ADD COLUMN IF NOT EXISTS farmer_mobile VARCHAR(32);
